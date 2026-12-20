# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Greedy, batch-one LinearSpec decoding with a local Qwen3.5 target."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..data._io import local_directory
from ..data.capture import load_target

if TYPE_CHECKING:
    from ..speculators_ext.model import LinearSpecDraftModel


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


def _propose(
    draft: LinearSpecDraftModel,
    prefix: list[int],
    context: Tensor,
    remaining: int,
    eos: set[int],
) -> list[int]:
    """Draft from the known anchor and the target rows strictly before it."""
    from ..speculators_ext.label_loss import project_logits

    a = len(prefix) - 1
    if context.shape[:2] != (1, a):
        raise ValueError("Expected exactly the target rows before the anchor")
    block = draft.block_size
    device = context.device
    # The training operators take aligned arrays. There are no target rows for
    # this block: the lift, recurrent states and context attention read only < a.
    # The auxiliary anchor feature loss returned by _run_top is unused.
    captures = F.pad(context, (0, 0, 0, block))
    tokens = F.pad(torch.tensor([prefix], device=device), (0, block - 1))
    docs = torch.zeros_like(tokens)
    positions = torch.arange(tokens.size(1), device=device)
    indices = positions[a:]
    anchor = indices[:1]
    bundles = draft.target_bundles(captures, docs, anchor)
    hidden, _ = draft._run_top(
        captures, tokens, anchor, docs, bundles, positions[None], indices
    )

    proposals = []
    for j in range(1, min(block, remaining + 1)):
        # Replay the causal head after every choice. Only score slot j: its
        # Markov writes consume tokens a..a+j-1, and its bigram lookup ends at
        # a+j-1. No target labels or future proposals are in the padded suffix.
        low, (successors, boosts) = draft._markov_factors(
            hidden, tokens, indices, bundles, captures, docs
        )
        logits = project_logits(
            hidden[:, j],
            draft.verifier_lm_head,
            low[:, j],
            draft._markov_low_head(),
            (successors[:, j], boosts[:, j]),
        )
        value, choice = logits[0].max(dim=-1)
        if not torch.isfinite(value):
            raise ValueError("Non-finite draft prediction")
        token = choice.item()
        proposals.append(token)
        if token in eos:
            break
        tokens[0, a + j] = token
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
    if not draft.top or draft.block_size < 2:
        raise ValueError("Expected a LinearSpec continuation draft, not a baseline")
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


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=local_directory, required=True)
    parser.add_argument("--draft", type=local_directory, required=True)
    parser.add_argument("--prompt", required=True, help="Raw text, no chat template")
    parser.add_argument("--max-new", type=int, default=32)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    if not args.prompt or args.max_new < 0:
        parser.error("Require a nonempty --prompt and nonnegative --max-new")
    if args.device == "cuda" and not torch.cuda.is_bf16_supported():
        parser.error("--device cuda requires a BF16-capable CUDA installation")

    # Load the target before importing Speculators: on CPU, Transformers must
    # select its PyTorch GDN implementation before optional extensions load.
    target = load_target(args.target, args.device)
    from transformers import AutoTokenizer

    from ..speculators_ext.model import LinearSpecDraftModel

    tokenizer = AutoTokenizer.from_pretrained(
        str(args.target), local_files_only=True, trust_remote_code=False
    )
    prompt = tokenizer.encode(args.prompt, add_special_tokens=False)
    if not prompt:
        parser.error("--prompt must encode to at least one token")
    draft = LinearSpecDraftModel.from_pretrained(
        args.draft, verifier=str(args.target)
    ).to(args.device)
    draft.config.fla_scan = False  # Use the PyTorch state scan on both devices.
    eos = target.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    result = generate(target, draft, prompt, max_new=args.max_new, eos_token_id=eos)
    text = tokenizer.decode(result.output_ids, skip_special_tokens=True)
    print(json.dumps({**asdict(result), "text": text}, ensure_ascii=False))


if __name__ == "__main__":
    main()
