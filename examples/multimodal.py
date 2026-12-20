# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Build prompt-only SGLang benchmark JSONL from local PNG and JPEG files."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

from linear_spec.data._io import json_rows, Row
from linear_spec.data.multimodal import benchmark_row, image_files, write_prompts


def prompts(args: argparse.Namespace) -> Iterator[Row]:
    if args.input:
        rows = json_rows([args.input])
        base = args.input.parent
    else:
        rows = [{"images": args.image, "prompt": args.prompt}]
        base = Path.cwd()
    for i, row in enumerate(rows):
        if row.keys() - {"images", "prompt", "id"}:
            raise ValueError(f"Row {i}: provide only images, prompt and optional id")
        paths = image_files(row, base)
        yield benchmark_row(
            row.get("id", f"local-{i}"),
            row.get("prompt"),
            [path.read_bytes() for path in paths],
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--image", action="extend", nargs="+", help="Local images in reading order"
    )
    source.add_argument(
        "--input", type=Path, help="JSONL with images and prompt per row"
    )
    parser.add_argument("--prompt", help="Plain user question for --image")
    parser.add_argument("--output", required=True, type=Path, help="New JSONL file")
    args = parser.parse_args()
    if (args.image is not None) != (args.prompt is not None):
        parser.error("Use --image with --prompt, or --input by itself")
    write_prompts(args.output, prompts(args))


if __name__ == "__main__":
    main()
