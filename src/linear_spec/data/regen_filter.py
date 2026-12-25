# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Validate regenerated text rows, filter incomplete responses and split by length."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path

from ._io import json_output, json_rows, Row, write_row


def validate(row: Row) -> None:
    """Check alignment before any filtering, slicing or tensor conversion."""
    ids, mask = row.get("input_ids"), row.get("loss_mask")
    if not isinstance(ids, list) or not isinstance(mask, list) or len(ids) != len(mask):
        raise ValueError("input_ids and loss_mask must be equal-length lists")
    if not ids or any(type(i) is not int or not 0 <= i < 2**63 for i in ids):
        raise ValueError("input_ids must contain nonnegative int64 token IDs")
    if any(not isinstance(bit, int) or bit not in (0, 1) for bit in mask):
        raise ValueError("loss_mask must be binary")
    if mask[0] or (1 in mask and mask.index(1) != mask.count(0)):
        raise ValueError("loss_mask must mark a prompt followed by one completion")
    if not isinstance(row.get("metadata", {}), dict):
        raise ValueError("metadata must be an object")


def keep(row: Row, max_total_tokens: int | None = None) -> str | None:
    """Return the rejection reason for a validated row, or None to keep it."""
    reason = row.get("metadata", {}).get(
        "finish_reason", row.get("finish_reason", "stop")
    )
    if reason != "stop":
        return "truncated" if reason == "length" else "incomplete"
    if not any(row["loss_mask"]):
        return "no_generated_tokens"
    if max_total_tokens is not None and len(row["input_ids"]) > max_total_tokens:
        return "too_long"
    return None


def route(row: Row, split_at: int, replay_fraction: float) -> tuple[bool, bool]:
    """Decide whether to include a row in the short and long phases, respectively."""
    if len(row["input_ids"]) > split_at:
        return False, True
    key = row.get("primary_id", row.get("id"))
    if key is None or key == "":
        key = row["input_ids"]
    digest = hashlib.sha256(str(key).encode()).digest()
    return True, int.from_bytes(digest[:4], "big") < replay_fraction * 2**32


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-total-tokens", type=int)
    parser.add_argument("--min-generated-tokens", type=int, default=1)
    parser.add_argument("--split-at", type=int)
    parser.add_argument("--long-output", type=Path)
    parser.add_argument("--replay-fraction", type=float, default=0.0)
    args = parser.parse_args(argv)
    if (args.split_at is None) != (args.long_output is None):
        parser.error("--split-at and --long-output go together")
    if not 0 <= args.replay_fraction <= 1 or (
        args.replay_fraction and not args.long_output
    ):
        parser.error("--replay-fraction must be in [0,1] and requires --long-output")
    if args.max_total_tokens is not None and args.max_total_tokens < 1:
        parser.error("--max-total-tokens must be positive")
    if args.min_generated_tokens < 1:
        parser.error("--min-generated-tokens must be positive")
    if args.long_output:
        if args.long_output.resolve() == args.output.resolve():
            parser.error("short and long outputs must differ")
        if args.split_at < 1 or (
            args.max_total_tokens and args.split_at > args.max_total_tokens
        ):
            parser.error("--split-at must be positive and at most --max-total-tokens")

    counts: Counter[str] = Counter()
    other = json_output(args.long_output) if args.long_output else nullcontext()
    with json_output(args.output) as short_file, other as long_file:
        for row in json_rows(args.input, validate):
            reason = keep(row, args.max_total_tokens)
            if not reason and sum(row["loss_mask"]) < args.min_generated_tokens:
                reason = "too_few_generated_tokens"
            counts[reason or "kept"] += 1
            if reason:
                continue
            short, long = (True, False)
            if long_file is not None:
                short, long = route(row, args.split_at, args.replay_fraction)
            if short:
                write_row(short_file, row)
            if long and long_file is not None:
                write_row(long_file, row)
                counts["replay" if short else "long"] += 1
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
