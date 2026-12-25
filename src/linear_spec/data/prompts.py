# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Select and deduplicate first user turns from local text files."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable, Iterable, Iterator, Sequence
from itertools import islice
from pathlib import Path

from ._io import json_output, json_rows, local_directory, Row, write_row


def first_user_turn(turns: Iterable[Row]) -> str | None:
    for turn in turns:
        if not isinstance(turn, dict):
            raise ValueError("Each turn must be an object")
        if turn.get("role", turn.get("from")) in ("user", "human"):
            text = turn.get("content", turn.get("value"))
            if not isinstance(text, str):
                raise ValueError("Expected a text-only user turn")
            return text.strip() or None
    return None


def prompt_text(row: Row) -> str | None:
    if isinstance(row.get("prompt"), str):
        return row["prompt"].strip() or None
    turns = row.get("messages", row.get("conversations"))
    if not isinstance(turns, list):
        raise ValueError("Expected a prompt string or a messages/conversations list")
    return first_user_turn(turns)


def prompt_id(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()


def select(
    rows: Iterable[Row],
    *,
    exclude: Iterable[str] = (),
    count_tokens: Callable[[str], int] | None = None,
    min_tokens: int = 1,
    max_tokens: int | None = None,
) -> Iterator[Row]:
    seen = set(exclude)
    for row in rows:
        text = prompt_text(row)
        if not text:
            continue
        key = prompt_id(text)
        if key in seen:
            continue
        result = {"id": key, "conversations": [{"role": "user", "content": text}]}
        if count_tokens is not None:
            count = count_tokens(text)
            if count < min_tokens or (max_tokens is not None and count > max_tokens):
                continue
            result["prompt_tokens"] = count
        seen.add(key)
        yield result


def _token_counter(directory: Path) -> Callable[[str], int]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(directory), local_files_only=True, trust_remote_code=False
    )
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, nargs="+", default=[])
    parser.add_argument("--tokenizer", type=local_directory)
    parser.add_argument("--min-tokens", type=int)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.min_tokens is not None or args.max_tokens is not None:
        if not args.tokenizer:
            parser.error("token limits require --tokenizer")
        if args.min_tokens is not None and args.min_tokens < 1:
            parser.error("--min-tokens must be positive")
        if args.max_tokens is not None and args.max_tokens < (args.min_tokens or 1):
            parser.error("--max-tokens must be at least --min-tokens")

    selected = select(
        json_rows(args.input),
        exclude=(row["id"] for row in json_rows(args.exclude)),
        count_tokens=_token_counter(args.tokenizer) if args.tokenizer else None,
        min_tokens=args.min_tokens or 1,
        max_tokens=args.max_tokens,
    )
    count = 0
    with json_output(args.output) as stream:
        for row in islice(selected, args.limit):
            write_row(stream, row)
            count += 1
    print(json.dumps({"selected": count}))


if __name__ == "__main__":
    main()
