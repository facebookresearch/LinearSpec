# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Prepare token ranks, a LinearSpec initialization stub or a trained baseline."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

STUB_MARKER = "linear_spec_stub"


def read_config(directory: Path) -> dict[str, Any]:
    raw = json.loads((directory / "config.json").read_text())
    return raw.get("text_config", raw)


def validate_target(target: dict[str, Any]) -> None:
    width = target.get("hidden_size")
    depth = target.get("num_hidden_layers")
    vocab = target.get("vocab_size")
    if (
        target.get("model_type") != "qwen3_5_text"
        or any(type(n) is not int for n in (width, depth, vocab))
        or (width, depth) not in {(2048, 24), (2560, 32), (4096, 32)}
        or vocab <= 0
    ):
        raise ValueError(
            "Expected a dense Qwen3.5 2B, 4B or 9B target with a vocabulary"
        )


def stub_config(target: dict[str, Any]) -> dict[str, Any]:
    """Describe the unused DFLASH runner for SGLang's draft-only dummy loader."""
    validate_target(target)
    depth = target["num_hidden_layers"]
    return {
        STUB_MARKER: "dflash-dummy-v1",
        "architectures": ["DFlashDraftModel"],
        "model_type": "qwen3",
        "dtype": "bfloat16",
        "hidden_size": target["hidden_size"],
        "vocab_size": target["vocab_size"],
        "num_target_layers": depth,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 128,
        "intermediate_size": 128,
        "max_position_embeddings": 262144,
        "dflash_config": {
            "block_size": 16,
            "target_layer_ids": [depth // 2],
            # Supply an in-vocabulary placeholder without adding a tokenizer entry.
            "mask_token": "<|linear_spec_unused_mask|>",
            "mask_token_id": 0,
        },
    }


def prepare_stub(target: Path, output: Path) -> None:
    config = stub_config(read_config(target))
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")


def dflash_config(cfg: dict[str, Any], target: dict[str, Any]) -> dict[str, Any]:
    """Translate input-layer capture indices into SGLang's output-layer indices."""
    if STUB_MARKER in cfg:
        raise ValueError("A LinearSpec initialization stub is not a trained baseline")
    if cfg.get("top_layers") or cfg.get("markov_head", "none") not in (
        "none",
        "vanilla",
    ):
        raise ValueError("Expected a DFlash or vanilla DSpark training checkpoint")
    if cfg["block_size"] != 16 or cfg.get("sample_from_anchor"):
        raise ValueError("Expected a 16-slot draft with an anchor in slot zero")
    layer = dict(cfg["transformer_layer_config"])
    for key in ("hidden_size", "vocab_size"):
        if layer[key] != target[key]:
            raise ValueError(f"Mismatched target {key}")
    ids = cfg["aux_hidden_state_layer_ids"]
    depth = target["num_hidden_layers"]
    if not ids or len(set(ids)) != len(ids) or min(ids) < 1 or max(ids) >= depth:
        raise ValueError(
            "Expected distinct decoder-input capture ids between 1 and depth - 1"
        )
    if layer["num_hidden_layers"] != 6 or layer["head_dim"] != 128:
        raise ValueError("Expected the six-layer Qwen3 DFlash backbone")
    for key in ("auto_map", "_name_or_path", "name_or_path"):
        layer.pop(key, None)
    layer.update(
        architectures=["DFlashDraftModel"],
        model_type="qwen3",
        dtype="bfloat16",
        num_target_layers=depth,
        tie_word_embeddings=target.get("tie_word_embeddings", False),
        max_window_layers=layer["num_hidden_layers"],
        dflash_config={
            "block_size": 16,
            "mask_token_id": cfg["mask_token_id"],
            "target_layer_ids": [i - 1 for i in ids],
        },
    )
    return layer


def prepare_baseline(source: Path, target: Path, output: Path) -> None:
    from safetensors import safe_open

    cfg = read_config(source)
    converted = dflash_config(cfg, read_config(target))
    weights = source / "model.safetensors"
    with safe_open(weights, framework="pt") as file:
        keys = set(file.keys())
        if not {"fc.weight", "norm.weight", "layers.0.self_attn.q_proj.weight"} <= keys:
            raise ValueError("Missing DFlash backbone weights")
        markov = {k for k in keys if k.startswith("markov.")}
        expected = (
            {f"markov.markov_w{i}.weight" for i in (1, 2)}
            if cfg.get("markov_head") == "vanilla"
            else set()
        )
        if markov != expected:
            raise ValueError(f"Unexpected Markov weights: {sorted(markov ^ expected)}")
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(weights, output / "model.safetensors")
    (output / "config.json").write_text(json.dumps(converted, indent=2) + "\n")


def rank_tokens(rows: Path, vocab: int):
    """Count only supervised response tokens. Ties go to the lower token id."""
    import torch
    from safetensors import safe_open

    counts = torch.zeros(vocab, dtype=torch.int64)
    for path in sorted(rows.glob("*.safetensors")):
        with safe_open(path, framework="pt") as file:
            ids, mask = file.get_tensor("token_ids"), file.get_tensor("loss_mask")
        if (
            ids.ndim != 1
            or ids.shape != mask.shape
            or ids.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(f"Expected token_ids and loss_mask vectors in {path}")
        response = ids[mask.bool()].long()
        if ((response < 0) | (response >= vocab)).any():
            raise ValueError(f"Out-of-vocabulary response id in {path}")
        counts.scatter_add_(0, response, torch.ones_like(response))
    if not counts.any():
        raise ValueError("No supervised tokens in the training captures")
    return counts.argsort(descending=True, stable=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    rank = commands.add_parser(
        "rank", help="Rank vocabulary ids by training response token count"
    )
    rank.add_argument("--captures", type=Path, required=True)
    baseline = commands.add_parser(
        "baseline", help="Convert DFlash or DSpark to the DFLASH loader format"
    )
    baseline.add_argument("--checkpoint", type=Path, required=True)
    stub = commands.add_parser(
        "stub", help="Write an initialization-only LinearSpec config (no weights)"
    )
    for sub in (rank, baseline, stub):
        sub.add_argument("--target", type=Path, required=True)
        sub.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "baseline":
        prepare_baseline(args.checkpoint, args.target, args.out)
    elif args.command == "stub":
        prepare_stub(args.target, args.out)
    else:
        from safetensors.torch import save

        order = rank_tokens(args.captures, read_config(args.target)["vocab_size"])
        with args.out.open("xb") as output:
            output.write(save({"token_rank": order}))


if __name__ == "__main__":
    main()
