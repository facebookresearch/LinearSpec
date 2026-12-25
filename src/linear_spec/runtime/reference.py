# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Greedy, batch-one LinearSpec decoding with a local Qwen3.5 target."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import zip_longest
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..data._io import local_directory
from ..data.capture import _torch_only, load_target
from ..models.pointer import PathPointer, PointerInputs, path_pointer

if TYPE_CHECKING:
    from ..speculators_ext.model import LinearSpecDraftModel


def resolve_device(requested: str) -> str:
    """Prefer native BF16 CUDA, without probing CUDA for explicit CPU runs."""
    if requested == "cpu":
        return "cpu"
    if requested not in ("auto", "cuda"):
        raise ValueError(f"Unknown device: {requested}")
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported(
        including_emulation=False
    ):
        return "cuda"
    if requested == "cuda":
        raise ValueError(
            "--device cuda requires native CUDA BF16 support; try --device cpu"
        )
    return "cpu"


def _require_full_draft(*, top: bool, gdn: bool, pointer: bool) -> None:
    if not top:
        raise ValueError("Expected a LinearSpec draft, not a baseline")
    if not gdn or not pointer:
        missing = "GDN Markov head" if not gdn else "bigram pointer"
        raise ValueError(
            f"This draft lacks the {missing}. Reference decoding requires "
            "a full LinearSpec draft. Use linear_spec.eval.evaluate for "
            "ablations."
        )


def _prepare_draft(target: nn.Module, draft: LinearSpecDraftModel) -> None:
    # These frozen tables are reloaded from the target, not trained in the
    # draft. Share them *before* moving the draft to avoid extra GPU copies.
    draft.embed_tokens.weight = target.get_input_embeddings().weight
    draft.verifier_lm_head.weight = target.get_output_embeddings().weight
    draft.lm_head.weight = draft.verifier_lm_head.weight
    draft.config.fla_scan = False
    draft.to(draft.embed_tokens.weight.device).eval()


@dataclass
class Generation:
    """Completion only. Neither prefill nor target bonuses count as proposals."""

    output_ids: list[int]
    proposed: int = 0
    accepted: int = 0
    verify_ct: int = 0


def _target_pass(
    target: nn.Module, tokens: list[int], layers: Sequence[int], rows: int
) -> tuple[list[int], Tensor]:
    """Run the entire sequence, but project only the last ``rows`` positions."""
    device = target.get_input_embeddings().weight.device
    output = target(
        input_ids=torch.tensor([tokens], device=device),
        use_cache=False,
        output_hidden_states=True,
        logits_to_keep=rows,
        return_dict=True,
    )
    if output.logits.shape[:2] != (1, rows):
        raise ValueError("Expected one target logit row per verification position")
    # hidden_states[i] is the input to decoder layer i, not its output.
    context = torch.cat([output.hidden_states[i] for i in layers], dim=-1)
    values, ids = output.logits[0].max(dim=-1)
    if not torch.isfinite(values).all():
        raise ValueError("Non-finite target prediction")
    return ids.tolist(), context.float()


def _score_slot(
    draft: LinearSpecDraftModel,
    context: Tensor,
    hidden: Tensor,
    base: Tensor,
    low: Tensor,
    hit: PathPointer,
) -> Tensor:
    """Combine the base logits, Markov bias and optional pointer correction."""
    head = draft.markov
    boost = None
    if hit.found:
        # Only a successor strictly before the anchor has a target KV value.
        if hit.successor < context.size(1):
            rows = draft._captured(context, draft.config.markov_pointer_layer)
            values = draft.top[-1].context_values(
                rows[hit.successor : hit.successor + 1]
            )
        else:
            values = hidden.new_zeros(1, head.pointer.kv_heads, head.pointer.head_dim)
        features = torch.cat(
            [base.new_tensor([hit.features]), base[:, hit.token : hit.token + 1] / 16],
            dim=-1,
        )
        pointer = PointerInputs(
            ids=base.new_tensor([hit.token], dtype=torch.long),
            found=base.new_ones(1, dtype=torch.bool),
            values=values,
            features=features,
        )
        low, boost = head.pointer(low, hidden, head.token, head.bias.weight, pointer)
    logits = base + head.bias(low)
    if boost is not None:
        logits[:, hit.token] += boost
    return logits


def _propose(
    draft: LinearSpecDraftModel,
    prefix: list[int],
    context: Tensor,
    remaining: int,
    eos: set[int],
) -> list[int]:
    """Draft from the known anchor and the target rows strictly before it."""
    a = len(prefix) - 1
    if context.shape[:2] != (1, a):
        raise ValueError("Expected exactly the target rows before the anchor")
    block = draft.block_size
    device = context.device
    # Only the unused auxiliary loss reads the anchor's placeholder input.
    # The lift, state scan and attention use target rows strictly before it.
    captures = F.pad(context, (0, 0, 0, 1))
    tokens = torch.tensor([prefix], device=device)
    docs = torch.zeros_like(tokens)
    positions = torch.arange(len(prefix), device=device)
    anchor = positions[-1:]
    slots = torch.arange(a, a + block, device=device)
    bundles = draft.target_bundles(captures, docs, anchor)
    with torch.autocast(
        device.type,
        dtype=torch.bfloat16,
        enabled=draft.embed_tokens.weight.dtype == torch.bfloat16,
    ):
        hidden, _ = draft._run_top(
            captures, tokens, anchor, docs, bundles, positions[None], slots
        )

    # The base scores do not depend on previous choices. Project all requested
    # rows together, omitting slot zero and any rows beyond the length budget.
    hidden = hidden[:, 1 : min(block, remaining + 1)]
    lm_head = draft.verifier_lm_head
    base = lm_head(hidden.to(lm_head.weight.dtype)).float()
    state = draft.markov.initial_state(bundles[draft.config.markov_state_layer].states)
    previous = tokens[:, -1]
    proposals = []
    for h, scores in zip(hidden.float().unbind(1), base.unbind(1)):
        low, state = draft.markov.step_low_rank(previous, h, state)
        hit = path_pointer(prefix, a, proposals, block)
        logits = _score_slot(draft, context, h, scores, low, hit)
        value, previous = logits.max(dim=-1)
        token = previous.masked_fill(~value.isfinite(), -1).item()
        if token < 0:
            raise ValueError("Non-finite draft prediction")
        proposals.append(token)
        if token in eos:
            break
    return proposals


@torch.inference_mode()
def generate(
    target: nn.Module,
    draft: LinearSpecDraftModel,
    prompt_ids: Sequence[int],
    *,
    max_new: int = 32,
    eos_token_id: int | Sequence[int] | None = None,
) -> Generation:
    """Generate from one unpadded prompt. Pass eval-mode models on one device.

    ``eos_token_id=None`` disables EOS stopping. The CLI supplies the target's
    stop ids. The first generated token comes from prefill; each subsequent
    verification uses one causal target pass over the prefix and all proposals.
    """
    prompt = list(prompt_ids)
    if not prompt or max_new < 0:
        raise ValueError("Expected a nonempty prompt and nonnegative max_new")
    _require_full_draft(
        top=bool(draft.top) and draft.block_size >= 2,
        gdn=draft.markov is not None and draft.config.markov_head == "gdn",
        pointer=getattr(draft.markov, "pointer", None) is not None,
    )
    if target.training or draft.training:
        raise ValueError("Call eval() on both models before decoding")
    eos = {eos_token_id} if isinstance(eos_token_id, int) else set(eos_token_id or ())
    if max_new == 0:
        return Generation([])

    layers = draft.target_layer_ids
    output, context = _target_pass(target, prompt, layers, rows=1)
    result = Generation(output)
    while len(output) < max_new and output[-1] not in eos:
        prefix = prompt + output
        proposals = _propose(draft, prefix, context, max_new - len(output), eos)
        # The anchor predicts proposal 1; the last proposal predicts the bonus.
        predictions, context = _target_pass(
            target, prefix + proposals, layers, rows=len(proposals) + 1
        )
        result.verify_ct += 1
        result.proposed += len(proposals)
        matched = 0
        for proposal, prediction in zip(proposals, predictions):
            if proposal != prediction:
                break
            matched += 1
        output.extend(proposals[:matched])
        result.accepted += matched
        if len(output) == max_new or output[-1] in eos:
            break
        # Discard the first mismatch and everything after it, including their
        # captured states. The correction (or all-match bonus) is the next anchor.
        context = context[:, : len(prefix) + matched]
        output.append(predictions[matched])
    return result


@torch.inference_mode()
def _plain_greedy(
    target: nn.Module, prompt: list[int], max_new: int, eos: set[int]
) -> list[int]:
    """Independent target-only baseline: one new token per full-prefix call."""
    device = target.get_input_embeddings().weight.device
    ids = []
    for _ in range(max_new):
        output = target(
            input_ids=torch.tensor([prompt + ids], device=device),
            use_cache=False,
            logits_to_keep=1,
            return_dict=True,
        )
        value, choice = output.logits[0, -1].max(dim=-1)
        if not value.isfinite():
            raise ValueError("Non-finite plain greedy prediction")
        token = choice.item()
        ids.append(token)
        if token in eos:
            break
    return ids


def _first_mismatch(
    speculative: list[int], greedy: list[int]
) -> dict[str, int | None] | None:
    """Compare completion ids, including EOS and unequal-length tails."""
    for index, (actual, expected) in enumerate(zip_longest(speculative, greedy)):
        if actual != expected:
            return {"index": index, "speculative_id": actual, "greedy_id": expected}
    return None


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=local_directory, required=True)
    parser.add_argument("--draft", type=local_directory, required=True)
    parser.add_argument("--prompt", required=True, help="Raw text, no chat template")
    parser.add_argument("--max-new", type=int, default=32)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Default: auto (native BF16 CUDA if available, otherwise FP32 CPU)",
    )
    parser.add_argument(
        "--check-greedy",
        action="store_true",
        help="Compare completion ids to plain greedy decoding; exit 1 on mismatch",
    )
    args = parser.parse_args(argv)
    if not args.prompt or args.max_new < 0:
        parser.error("Require a nonempty --prompt and nonnegative --max-new")
    # Reject unsupported checkpoints before loading the target or any weights.
    try:
        config = json.loads((args.draft / "config.json").read_text())
        if not isinstance(config, dict):
            raise ValueError("Expected a JSON object in the draft config.json")
        _require_full_draft(
            top=bool(config.get("top_layers")),
            gdn=config.get("markov_head") == "gdn",
            pointer=config.get("markov_pointer") is True,
        )
    except (OSError, ValueError) as exc:
        parser.error(f"--draft: {exc}")
    try:
        device = resolve_device(args.device)
    except ValueError as exc:
        parser.error(str(exc))

    # Select Transformers' PyTorch GDN and convolution on CUDA as well as CPU,
    # before importing Speculators or any optional extension it may load.
    with _torch_only():
        target = load_target(args.target, device)
    from transformers import AutoTokenizer

    from ..speculators_ext.model import LinearSpecDraftModel

    tokenizer = AutoTokenizer.from_pretrained(
        str(args.target), local_files_only=True, trust_remote_code=False
    )
    prompt = tokenizer.encode(args.prompt, add_special_tokens=False)
    if not prompt:
        parser.error("--prompt must encode to at least one token")
    draft = LinearSpecDraftModel.from_pretrained(args.draft, verifier=str(args.target))
    _prepare_draft(target, draft)
    eos = target.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    result = generate(target, draft, prompt, max_new=args.max_new, eos_token_id=eos)
    text = tokenizer.decode(result.output_ids, skip_special_tokens=True)
    record = {**asdict(result), "text": text, "device": device}
    mismatch = None
    if args.check_greedy:
        stops = {eos} if isinstance(eos, int) else set(eos or ())
        greedy = _plain_greedy(target, prompt, args.max_new, stops)
        mismatch = _first_mismatch(result.output_ids, greedy)
        record["greedy_match"] = mismatch is None
        if mismatch is not None:
            record["first_mismatch"] = mismatch
    print(json.dumps(record, ensure_ascii=False))
    if mismatch is not None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
