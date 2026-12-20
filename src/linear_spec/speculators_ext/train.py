# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Train one drafter on a local directory of labeled Qwen3.5 captures."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors import safe_open
from torch import Tensor

from ..data._io import fresh_output
from ..data.positions import read_positions
from .distributed import Workers, local_workers

if TYPE_CHECKING:
    from .model import LinearSpecConfig, LinearSpecDraftModel


def _read_mask(path: Path, f: safe_open) -> Tensor:
    mask = f.get_tensor("loss_mask")
    if mask.ndim != 1 or not ((mask == 0) | (mask == 1)).all():
        raise ValueError(f"{path}: expected a binary loss_mask vector")
    return mask


def _has_anchors(path: Path, model: LinearSpecDraftModel) -> bool:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        mask = _read_mask(path, f)
        if mask[: -model.block_size].any():
            return True
        # Only skipped files bypass the normal per-rank read. Validate them here
        # so a malformed capture cannot be mistaken for a short document.
        _read_capture(path, model.config, f, mask)
        return False


def read_capture(path: Path, config: LinearSpecConfig) -> dict[str, Tensor]:
    """Read one document, preserving the order of the captured residual streams."""
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return _read_capture(path, config, f, _read_mask(path, f))


def _read_capture(
    path: Path, config: LinearSpecConfig, f: safe_open, mask: Tensor
) -> dict[str, Tensor]:
    layers = json.loads((f.metadata() or {}).get("capture_ids", "null"))
    if layers != list(config.aux_hidden_state_layer_ids):
        raise ValueError(
            f"{path}: capture_ids {layers} != {config.aux_hidden_state_layer_ids}"
        )
    tokens = f.get_tensor("token_ids")
    hidden = f.get_tensor("aux_hidden_states")
    targets = f.get_tensor("target_ids")
    coordinates = read_positions(f, mask)
    if tokens.ndim != 1 or tokens.shape != mask.shape or tokens.shape != targets.shape:
        raise ValueError(
            f"{path}: expected token_ids, loss_mask and target_ids of shape [T]"
        )
    shape = (tokens.numel(), len(layers), config.transformer_layer_config.hidden_size)
    if hidden.shape != shape or not hidden.is_floating_point():
        raise ValueError(
            f"{path}: expected floating-point aux_hidden_states of shape {shape}"
        )
    for ids in (tokens, targets):
        if (
            ids.dtype not in (torch.int32, torch.int64)
            or ((ids < 0) | (ids >= config.draft_vocab_size)).any()
        ):
            raise ValueError(f"{path}: invalid vocabulary indices")
    return {
        **coordinates,
        "hidden_states": hidden.flatten(1)[None],
        "input_ids": tokens.long()[None],
        "document_ids": torch.zeros_like(tokens, dtype=torch.long)[None],
        "target_ids": targets.long()[None],
        "loss_mask": mask.bool()[None],
    }


def optimizer_for(model: LinearSpecDraftModel, lr: float) -> torch.optim.AdamW:
    copied = {name for name, _ in model._low_lr_parameters()}
    groups = [[], []]
    for name, param in model.named_parameters():
        if param.requires_grad:
            groups[int(name in copied)].append(param)
    return torch.optim.AdamW(
        [
            {"params": groups[0], "lr": lr},
            {"params": groups[1], "lr": lr * model.config.top_lr_scale},
        ],
        weight_decay=0.0,
    )


def _schedule(step: int, total: int) -> float:
    warmup = int(total * 0.04)
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup)))


def _new_model(args: argparse.Namespace) -> LinearSpecDraftModel:
    # The core installation can inspect CLI options without the training stack.
    try:
        from .arms import config_for_arm
        from .model import LinearSpecConfig, LinearSpecDraftModel
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"Missing training dependency {exc.name}. See docs/setup.md for the "
            "training environment and pinned Speculators revision."
        ) from exc

    if args.init_draft is not None:
        if args.lift_init is not None or args.mask_token_id is not None:
            raise ValueError(
                "--init-draft restores the lift and mask token from the draft"
            )
        config = LinearSpecConfig.from_pretrained(
            str(args.init_draft.resolve(strict=True)), local_files_only=True
        )
        config.transformer_layer_config._attn_implementation = (
            "eager" if args.device == "cpu" else "simple_flex_attention"
        )
        return LinearSpecDraftModel.from_pretrained(
            args.init_draft, verifier=str(args.model), config=config
        )
    config = config_for_arm(
        str(args.model),
        args.arms,
        args.arm,
        lift_init=args.lift_init,
        mask_token_id=args.mask_token_id,
        device=args.device,
    )
    model = LinearSpecDraftModel(config)
    model.load_verifier_weights()
    return model


@dataclass(frozen=True)
class TrainingBackend:
    backend: str
    ce_rows: int
    paper_version: str | None = None


def _configure_backend(
    model: LinearSpecDraftModel,
    *,
    backend: str,
    device: str,
    ce_rows: int | None,
    reference_ce_rows: int = 256,
) -> TrainingBackend:
    reference = TrainingBackend("reference", ce_rows or reference_ce_rows)
    if backend == "reference":
        return reference
    if device != "cuda":
        reason = "requires --device cuda"
    elif ce_rows is not None and ce_rows % 16:
        reason = "requires --ce-rows to be a multiple of 16"
    else:
        from .paper_loss import paper_version

        # Inspect the actual configuration, including for --init-draft. Once
        # selected, never hide a kernel error by retrying in reference mode.
        if paper_version(model.config) is not None:
            version = model.enable_paper_training()
            return TrainingBackend("paper", ce_rows or 2048, version)
        reason = "requires a compatible LinearSpec target-top recipe, not a baseline or custom shape"
    if backend == "paper":
        raise ValueError(f"--backend paper {reason}")
    return reference


def train(args: argparse.Namespace) -> TrainingBackend:
    with local_workers(args.device) as workers:
        return _train(args, workers)


def _train(args: argparse.Namespace, workers: Workers) -> TrainingBackend:
    files = []
    with workers.checked("input paths"):
        if workers.rank == 0:
            if args.output.exists() or args.output.is_symlink():
                raise FileExistsError(f"Use a new output directory, not {args.output}")
            files = sorted(
                p
                for p in args.captures.iterdir()
                if p.is_file() and p.suffix == ".safetensors"
            )
            if not files:
                raise ValueError("No .safetensors captures found")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    with workers.checked("model initialization"):
        model = _new_model(args).to(args.device).train()
        # Install the backend before enabling its checkpointing hooks.
        selected = _configure_backend(
            model,
            backend=args.backend,
            device=args.device,
            ce_rows=args.ce_rows,
            reference_ce_rows=args.reference_ce_rows,
        )
        if args.gradient_checkpointing:
            model.gradient_checkpointing_enable()
        optimizer = optimizer_for(model, args.lr)
    if args.device == "cuda" and workers.rank == 0:
        print(json.dumps(asdict(selected)), flush=True)
    files, skipped = workers.manifest(files, lambda path: _has_anchors(path, model))
    forward = workers.wrap(model)
    if workers.size > 1:
        # Same initialization and shuffle, independent anchor sampling streams.
        torch.manual_seed((args.seed + workers.rank) % (1 << 64))
    updates = len(files) // workers.size
    horizon = min(args.max_steps or math.inf, args.epochs * updates)
    base_rates = [group["lr"] for group in optimizer.param_groups]
    step = 0
    for epoch in range(args.epochs):
        rng.shuffle(files)
        for path in workers.shard(files):
            with workers.checked(f"reading {path}"):
                batch = read_capture(path, model.config)
                eligible = int(batch["loss_mask"][0, : -model.block_size].sum())
                if not eligible:
                    raise ValueError(
                        f"{path}: capture became ineligible after selection"
                    )
                count = min(args.max_anchors, eligible)
                batch = {k: v.to(args.device) for k, v in batch.items()}
                if args.device == "cpu":
                    batch["hidden_states"] = batch["hidden_states"].float()
            for group, base_lr in zip(optimizer.param_groups, base_rates):
                group["lr"] = base_lr * _schedule(step, horizon)
            optimizer.zero_grad(set_to_none=True)
            with workers.checked(f"forward on {path}"):
                with torch.autocast(
                    args.device, dtype=torch.bfloat16, enabled=args.device == "cuda"
                ):
                    _, loss, metrics = forward(
                        **batch, max_anchors=count, ce_rows=selected.ce_rows
                    )
                if not metrics["full_acc_total"].item():
                    raise ValueError(
                        f"{path}: no supervised slots following sampled anchors"
                    )
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at step {step}")
            loss.backward()
            with workers.checked("optimizer step"):
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()
            step += 1
            if step == 1 or step % args.log_every == 0:
                record = {
                    "epoch": epoch + 1,
                    "step": step,
                    **workers.metrics(loss, count, metrics),
                    "lr": optimizer.param_groups[0]["lr"],
                }
                if workers.rank == 0:
                    print(json.dumps(record), flush=True)
            if step == horizon:
                break
        if step == horizon:
            break
    summary = {"steps": step, "skipped_documents": skipped, "output": str(args.output)}
    if workers.size == 1:
        model.save_draft(args.output)
    else:
        summary.update(
            world_size=workers.size,
            documents_trained=step * workers.size,
            dropped_per_epoch=len(files) % workers.size,
        )
        with workers.checked("checkpoint"):
            if workers.rank == 0:
                # Publish the ordinary unwrapped draft only after both files exist.
                with fresh_output(args.output) as staged:
                    model.save_draft(staged)
    if workers.rank == 0:
        print(json.dumps(summary), flush=True)
    return selected


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main(
    argv: Sequence[str] | None = None,
    *,
    default_arms: Path | None = None,
    reference_ce_rows: int = 256,
) -> TrainingBackend:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "For single-node DDP, launch with torchrun --standalone "
            "--nproc-per-node=N. Each update uses N documents; incomplete "
            "groups are dropped. See docs/distributed.md."
        ),
    )
    parser.add_argument(
        "--model", type=Path, required=True, help="Local Qwen3.5 directory"
    )
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="New checkpoint directory"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--arm",
        help=(
            "Recipe alias (linearspec-4b, dflash-4b or dspark-4b; also 2b and 9b) "
            "or original key in arms.json"
        ),
    )
    source.add_argument(
        "--init-draft", type=Path, help="Continue a saved draft with a new optimizer"
    )
    parser.add_argument("--arms", type=Path, default=default_arms)
    parser.add_argument(
        "--lift-init", type=Path, help="Local entry-projection fit for LinearSpec"
    )
    parser.add_argument(
        "--mask-token-id", type=int, help="Override the local tokenizer's mask token"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--backend",
        choices=("auto", "paper", "reference"),
        default="auto",
        help="Auto uses paper for supported CUDA LinearSpec drafts and aligned CE chunks, otherwise reference",
    )
    parser.add_argument("--max-anchors", type=_positive, default=64)
    parser.set_defaults(reference_ce_rows=reference_ce_rows)
    parser.add_argument(
        "--ce-rows",
        type=_positive,
        help=f"CE chunk size: paper uses multiples of 16 (default 2048); reference defaults to {reference_ce_rows}",
    )
    parser.add_argument("--epochs", type=_positive, default=1)
    parser.add_argument("--max-steps", type=_positive)
    parser.add_argument("--lr", type=float, default=8.5e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=_positive, default=10)
    parser.add_argument(
        "--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True
    )
    args = parser.parse_args(argv)
    if args.arm and not args.arms:
        parser.error("--arm requires --arms")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite and positive")
    if args.backend == "paper":
        if args.device != "cuda":
            parser.error("--backend paper requires --device cuda")
        if args.ce_rows is not None and args.ce_rows % 16:
            parser.error("--backend paper requires --ce-rows to be a multiple of 16")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested but CUDA is unavailable")
    return train(args)


if __name__ == "__main__":
    main()
