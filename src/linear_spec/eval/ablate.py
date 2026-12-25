# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Paired offline memory interventions on a local LinearSpec training checkpoint."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from safetensors import safe_open
from torch import Tensor

from ..data._io import json_output, write_row
from ..target_model.state_recompute import AnchorBundle
from .evaluate import anchor_positions, block_records, read_capture
from .tau import greedy_al, summarize

if TYPE_CHECKING:
    from ..speculators_ext.model import LinearSpecDraftModel

WINDOW = 4096
SWAP = "swap-recurrent-offset"
INTERVENTIONS = ("zero-recurrent", "window-4096", "remove-image-kv", SWAP)


def _groups(data: Path, pairs: Path | None) -> list[tuple[Path, ...]]:
    files = {p.name: p for p in sorted(data.glob("*.safetensors")) if p.is_file()}
    if not files:
        raise ValueError("No capture files")
    if pairs is None:
        return [(p,) for p in files.values()]
    names = json.loads(pairs.read_text(encoding="utf-8"))
    if not isinstance(names, list) or not names:
        raise ValueError("Expected a nonempty JSON list of capture filename pairs")
    used = set()
    groups = []
    for pair in names:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("Each swap pair must contain two capture filenames")
        for name in pair:
            if not isinstance(name, str) or name not in files or name in used:
                raise ValueError(f"Unknown or repeated swap capture: {name!r}")
            used.add(name)
        groups.append(tuple(files[name] for name in pair))
    return groups


def _image_rows(path: Path, batch: dict, verifier: Path) -> Tensor:
    """Keep non-image rows in order; do not infer placeholders from RoPE axes."""
    from transformers import Qwen3_5Config

    with safe_open(path, framework="pt") as f:
        if "position_ids" not in batch or "image_grid_thw" not in f.keys():
            raise ValueError(f"{path}: expected M-RoPE positions and image_grid_thw")
        grid = f.get_tensor("image_grid_thw")
    config = Qwen3_5Config.from_pretrained(str(verifier), local_files_only=True)
    merge = config.vision_config.spatial_merge_size
    ids = batch["input_ids"][0]
    image = ids == config.image_token_id
    if (
        grid.ndim != 2
        or grid.shape[1] != 3
        or not len(grid)
        or grid.dtype not in (torch.int32, torch.int64)
        or (grid <= 0).any()
        or merge <= 0
        or (grid[:, 1:] % merge).any()
        or int(grid.prod(1).sum()) != int(image.sum()) * merge**2
        or (image & batch["loss_mask"][0].bool()).any()
    ):
        raise ValueError(f"{path}: image grid and prompt placeholders disagree")
    return (~image).nonzero(as_tuple=True)[0]


def _recurrent(
    own: dict[int, AnchorBundle], donor: dict[int, AnchorBundle] | None = None
) -> dict[int, AnchorBundle]:
    # The head reads the same last recurrent state. Histories also feed the lift.
    return {
        layer: AnchorBundle(
            torch.zeros_like(b.states) if donor is None else donor[layer].states,
            b.conv_history,
        )
        for layer, b in own.items()
    }


@torch.no_grad()
def _evaluate_group(
    model: LinearSpecDraftModel,
    paths: tuple[Path, ...],
    verifier: Path,
    intervention: str,
    pointers: Sequence[str],
    anchors: int,
    device: str,
) -> Iterator[dict[str, Any]]:
    from ..speculators_ext.model import OfflineReads

    batches = [read_capture(p, model.target_layer_ids, device) for p in paths]
    positions = []
    for path, batch in zip(paths, batches):
        mask = batch["loss_mask"]
        starts = anchor_positions(mask, model.block_size)
        if not starts.numel() or not mask[0, starts[0] :].all():
            raise ValueError(
                f"{path}: need a contiguous supervised suffix longer than one block"
            )
        for key in ("input_ids", "target_ids"):
            ids = batch[key]
            if ((ids < 0) | (ids >= model.verifier_vocab_size)).any():
                raise ValueError(f"{path}: invalid {key}")
        positions.append(starts)
    if intervention == SWAP:
        # A fixed response-token offset, NOT a simulation of a live two-request
        # scheduler. Both directions and both controls use the common prefix.
        prompts = [b["input_ids"][0, : a[0]] for b, a in zip(batches, positions)]
        if any(not len(p) for p in prompts) or torch.equal(*prompts):
            raise ValueError("Swap needs two distinct, nonempty prompts")
    rows = None
    if intervention == "remove-image-kv":
        rows = _image_rows(paths[0], batches[0], verifier)
    count = min(map(len, positions))
    for start in range(0, count, anchors):
        chunks = [a[start : min(start + anchors, count)] for a in positions]
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            bundles = [
                model.target_bundles(
                    b["hidden_states"],
                    b["document_ids"],
                    a,
                    torch.bfloat16 if device == "cuda" else None,
                )
                for b, a in zip(batches, chunks)
            ]
        for i, (path, batch, chunk) in enumerate(zip(paths, batches, chunks)):
            own = bundles[i]
            changed = own
            if intervention == "zero-recurrent":
                changed = _recurrent(own)
            elif intervention == SWAP:
                changed = _recurrent(own, bundles[1 - i])
            for pointer in pointers:
                control = OfflineReads(chunk, own, pointer == "on")
                treatment = OfflineReads(
                    chunk,
                    changed,
                    pointer == "on",
                    window=WINDOW if intervention == "window-4096" else 0,
                    context_rows=rows,
                )
                for name, reads in (("baseline", control), (intervention, treatment)):
                    with torch.autocast(
                        device, dtype=torch.bfloat16, enabled=device == "cuda"
                    ):
                        outputs = model._backbone_forward(
                            **batch, max_anchors=len(chunk), reads=reads
                        )
                    records = block_records(
                        outputs, model.block_size, path.stem, WINDOW
                    )
                    del outputs
                    for j, record in enumerate(records):
                        record.update(intervention=name, pointer=pointer)
                        if name == SWAP:
                            record.update(
                                donor=paths[1 - i].stem,
                                donor_anchor=int(chunks[1 - i][j]),
                            )
                        if name == "remove-image-kv":
                            record["removed_rows"] = batch["input_ids"].numel() - len(
                                rows
                            )
                        yield record


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Full training draft, not a serving conversion",
    )
    parser.add_argument("--verifier", type=Path, required=True)
    parser.add_argument(
        "--data", type=Path, required=True, help="One labeled capture per document"
    )
    parser.add_argument("--intervention", choices=INTERVENTIONS, required=True)
    parser.add_argument("--pointer", choices=("off", "on", "both"), default="off")
    parser.add_argument(
        "--pairs",
        type=Path,
        help=f"Required only for {SWAP}: JSON list of capture filename pairs",
    )
    parser.add_argument(
        "--anchors", type=int, default=32, help="Max anchors per forward per document"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--out", type=Path, help="New JSONL file of labeled per-anchor records"
    )
    args = parser.parse_args(argv)
    if (args.intervention == SWAP) != (args.pairs is not None):
        parser.error(f"--pairs is required for {SWAP} and invalid otherwise")
    if args.anchors <= 0:
        parser.error("--anchors must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    groups = _groups(args.data, args.pairs)
    from ..speculators_ext.model import LinearSpecDraftModel

    verifier = args.verifier.resolve(strict=True)
    model = LinearSpecDraftModel.from_pretrained(
        args.checkpoint, verifier=str(verifier)
    )
    if not model.top or not model.config.markov_pointer or not model.top[-1].lag_heads:
        parser.error(
            "Expected a LinearSpec checkpoint trained with pointer and successor read"
        )
    model.to(args.device).eval()
    pointers = ("off", "on") if args.pointer == "both" else (args.pointer,)
    results = defaultdict(list)
    with json_output(args.out) if args.out else nullcontext() as stream:
        for group in groups:
            for record in _evaluate_group(
                model,
                group,
                verifier,
                args.intervention,
                pointers,
                args.anchors,
                args.device,
            ):
                results[record["pointer"], record["intervention"]].append(record)
                if stream is not None:
                    write_row(stream, record)
    report = {}
    for pointer in pointers:
        pair = {}
        for name in ("baseline", args.intervention):
            records = results[pointer, name]
            pair[name] = {"anchors": summarize(records), "greedy": greedy_al(records)}
        al = pair[args.intervention]["greedy"]["all"]["al"]
        base = pair["baseline"]["greedy"]["all"]["al"]
        pair["offline_al_change_pct"] = 100 * (al / base - 1)
        if args.intervention == "window-4096":
            pair["anchors_past_window"] = sum(r["context"] > WINDOW for r in records)
        report[pointer] = pair
    summary = {
        "protocol": "offline_full_blocks",
        "documents": sum(map(len, groups)),
        "pointer": report,
    }
    if args.pointer == "both":
        summary["pointer_on_vs_off_pct"] = {
            name: 100
            * (
                report["on"][name]["greedy"]["all"]["al"]
                / report["off"][name]["greedy"]["all"]["al"]
                - 1
            )
            for name in ("baseline", args.intervention)
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
