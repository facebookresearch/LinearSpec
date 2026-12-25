# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Dense offline accepted length on local, labeled decoder-input captures."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from torch import Tensor

from ..data.positions import read_positions
from .tau import acceptance, context_bucket, greedy_al, summarize


def capture_positions(capture_ids: Sequence[int], wanted: Sequence[int]) -> list[int]:
    if not capture_ids or len(set(capture_ids)) != len(capture_ids):
        raise ValueError("Capture must have distinct layer ids")
    missing = set(wanted) - set(capture_ids)
    if missing:
        raise ValueError(f"Capture is missing layer inputs {sorted(missing)}")
    return [capture_ids.index(i) for i in wanted]


def read_capture(
    path: Path, wanted: Sequence[int], device: str = "cpu"
) -> dict[str, Tensor | None]:
    with safe_open(path, framework="pt") as file:
        metadata = file.metadata() or {}
        if "capture_ids" not in metadata:
            raise ValueError(f"Missing capture_ids metadata in {path}")
        ids = json.loads(metadata["capture_ids"])
        positions = capture_positions(ids, wanted)
        tokens, mask, labels, hidden = (
            file.get_tensor(k)
            for k in ("token_ids", "loss_mask", "target_ids", "aux_hidden_states")
        )
        coordinates = read_positions(file, mask)
    if tokens.ndim != 1 or tokens.shape != mask.shape or labels.shape != tokens.shape:
        raise ValueError(
            "Expected equal length token_ids, loss_mask and target_ids vectors"
        )
    if tokens.dtype not in (torch.int32, torch.int64) or labels.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError("Expected integer token_ids and target_ids")
    if hidden.ndim != 3 or hidden.shape[:2] != (tokens.numel(), len(ids)):
        raise ValueError("Expected aux_hidden_states [tokens, captured layers, width]")
    if not hidden.is_floating_point() or not ((mask == 0) | (mask == 1)).all():
        raise ValueError("Expected floating hidden states and a binary loss_mask")
    if positions != list(range(len(ids))):
        hidden = hidden[:, positions]
    return {
        "hidden_states": hidden.flatten(1)[None].to(
            device=device, dtype=torch.float32 if device == "cpu" else hidden.dtype
        ),
        "input_ids": tokens.long()[None].to(device),
        "target_ids": labels.long()[None].to(device),
        "loss_mask": mask.long()[None].to(device),
        **{name: tensor.to(device) for name, tensor in coordinates.items()},
        "verifier_last_hidden_states": None,
        "document_ids": torch.zeros(1, len(tokens), dtype=torch.long, device=device),
    }


def anchor_positions(mask: Tensor, block: int) -> Tensor:
    """Use the same full-block boundary as Speculators' anchor sampler."""
    valid = mask.reshape(-1).bool().clone()
    valid[-block:] = False
    return valid.nonzero().flatten()


@contextmanager
def fixed_anchors(positions: Tensor) -> Iterator[None]:
    """Temporarily replace the random sampler in this single-threaded evaluator."""
    from speculators.models.dflash import core

    sampler = core.select_anchors

    def select(
        loss_mask: Tensor, num_anchors: int, block_size: int
    ) -> tuple[Tensor, Tensor]:
        if num_anchors != len(positions):
            raise RuntimeError("Unexpected anchor count")
        return positions, torch.ones_like(positions, dtype=torch.bool)

    core.select_anchors = select
    try:
        yield
    finally:
        core.select_anchors = sampler


def block_records(
    outputs: tuple[Tensor, ...], block: int, sample: str, window: int
) -> list[dict[str, Any]]:
    _, logits, targets, aligned, indices = outputs
    starts = indices.reshape(-1, block)[:, 0]
    valid = aligned.reshape(-1, block).bool()
    draft = logits.argmax(-1).reshape(-1, block)
    tau, accepted = acceptance(draft, targets.reshape(-1, block), valid)
    buckets = context_bucket(starts, window)
    stats = torch.cat(
        [starts[:, None], buckets[:, None], tau[:, None], accepted], dim=1
    )
    return [
        {
            "sample": sample,
            "anchor": a,
            "context": a,
            "bucket": b,
            "tau": t,
            "accepted": slots,
        }
        for a, b, t, *slots in stats[valid[:, 1]].tolist()
    ]


@torch.no_grad()
def evaluate_dense(
    model: Any,
    batch: Mapping[str, Tensor | None],
    anchors: int,
    window: int,
    sample: str,
) -> Iterator[dict[str, Any]]:
    mask = batch["loss_mask"]
    if mask is None:
        raise ValueError("Missing loss mask")
    positions = anchor_positions(mask, model.block_size)
    for chunk in positions.split(anchors):
        if not chunk.numel():
            continue
        with (
            fixed_anchors(chunk),
            torch.autocast(
                mask.device.type, dtype=torch.bfloat16, enabled=mask.is_cuda
            ),
        ):
            outputs = model._backbone_forward(**batch, max_anchors=len(chunk))
        records = block_records(outputs, model.block_size, sample, window)
        del outputs
        yield from records


def install_long_attention() -> None:
    # Eager flex attention materializes a dense [heads, queries, keys] tensor.
    import speculators.models.attention as attention
    from torch.nn.attention.flex_attention import flex_attention
    from ..models import target_top

    compiled = torch.compile(flex_attention, dynamic=True)

    def dispatch(query: Tensor, key: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        keys = key.shape[-2]
        fn = (
            compiled
            if keys > 16384 or query.shape[-2] * keys > 8192 * 16384
            else flex_attention
        )
        return fn(query, key, *args, **kwargs)

    attention.flex_attention = target_top.flex_attention = dispatch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Training draft directory, not the SGLang conversion",
    )
    parser.add_argument(
        "--verifier", type=Path, required=True, help="Local Qwen3.5 target"
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Directory of per-document capture safetensors",
    )
    parser.add_argument(
        "--anchors", type=int, default=64, help="Maximum anchors per forward"
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda",
        help="Use CPU for tiny sanity checks only",
    )
    parser.add_argument(
        "--window", type=int, default=4096, help="Context bucket boundary"
    )
    parser.add_argument(
        "--out", type=Path, help="New JSONL file for per-anchor metrics"
    )
    args = parser.parse_args()
    paths = sorted(args.data.glob("*.safetensors"))
    if not paths or min(args.anchors, args.window) < 1:
        parser.error("Require captures and positive --anchors and --window")
    if args.out and args.out.exists():
        parser.error("--out must not exist")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    from ..speculators_ext.model import LinearSpecDraftModel

    model = (
        LinearSpecDraftModel.from_pretrained(
            str(args.checkpoint.resolve(strict=True)),
            verifier=str(args.verifier.resolve(strict=True)),
        )
        .to(args.device)
        .eval()
    )
    if args.device == "cuda":
        install_long_attention()
    records = []
    for path in paths:
        batch = read_capture(path, list(model.target_layer_ids), args.device)
        records.extend(
            evaluate_dense(model, batch, args.anchors, args.window, path.stem)
        )
        del batch
    if not records:
        parser.error("No supervised full blocks in these captures")
    if args.out:
        with args.out.open("x") as output:
            for record in records:
                output.write(json.dumps(record) + "\n")
    print(
        json.dumps(
            {"anchors": summarize(records), "greedy": greedy_al(records)}, indent=2
        )
    )


if __name__ == "__main__":
    main()
