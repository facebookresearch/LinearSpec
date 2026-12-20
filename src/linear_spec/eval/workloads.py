# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Build local, prompt-only workloads for linear_spec.eval.benchmark."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from collections.abc import Iterator, Sequence
from contextlib import ExitStack
from io import BytesIO
from itertools import islice
from pathlib import Path
from typing import Any

from ..data import multimodal
from ..data._io import json_output, json_rows, local_directory, Row, write_row
from .benchmark import request_body, request_fingerprint

_SHORT_FIELDS = {
    "gsm8k": "question",
    "math": "problem",
    "humaneval": "prompt",
    "mbpp": "text",
    "chat": "prompt",
}
_LONG_TASKS = ("qa", "qa-thinking", "summary", "code", "chat", "tracking")
_LENGTHS = (8192, 32768, 131072)


def _tokenizer(path: Path) -> Any:
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        str(path), local_files_only=True, trust_remote_code=False
    )


def _field(row: Row, name: str) -> str:
    return multimodal._plain_text(row.get(name), name)


def _messages(row: Row, family: str, task: str) -> list[Row]:
    if family == "short":
        prompt = _field(row, _SHORT_FIELDS[task])
        if task == "humaneval":
            prompt = (
                f"Complete the following Python function.\n\n```python\n{prompt}\n```"
            )
        elif task == "mbpp":
            prompt = f"Write a Python function for this task:\n\n{prompt}"
    elif task == "chat":
        turns = row.get("messages")
        if not isinstance(turns, list) or not turns or len(turns) % 2 != 1:
            raise ValueError("Expected alternating messages ending in a user turn")
        messages = []
        for i, turn in enumerate(turns):
            role = "assistant" if i % 2 else "user"
            if not isinstance(turn, dict) or turn.get("role") != role:
                raise ValueError(f"Expected a {role} message at index {i}")
            messages.append({"role": role, "content": _field(turn, "content")})
        return messages
    elif task == "tracking":
        prompt = _field(row, "prompt")
    else:
        context = _field(row, "context")
        if task == "summary":
            prompt = (
                f"Summarize the following document and its main findings.\n\n{context}"
            )
        elif task == "code":
            prompt = (
                f"Complete the code at the end of this repository excerpt.\n\n{context}"
            )
        else:
            question = _field(row, "question")
            prompt = (
                "Answer the question step by step using the document. Quote the "
                "relevant passages verbatim to support your answer.\n\n"
                f"{context}\n\nQuestion: {question}"
            )
    return [{"role": "user", "content": prompt}]


def _render(tokenizer: Any, messages: list[Row], thinking: bool) -> str:
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
    )


def _encode(tokenizer: Any, text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False, truncation=False)


def _log_tokens(tokenizer: Any, rng: random.Random, budget: int) -> list[int]:
    """A deterministic stream of ASCII distractors, shared across lengths."""
    ids = []
    while len(ids) < budget:
        block = "".join(
            f"Station {rng.randrange(1000):03d} recorded {rng.randrange(100)} mm "
            f"of rain and a temperature of {rng.randrange(40)} degrees.\n"
            for _ in range(256)
        )
        chunk = _encode(tokenizer, block)
        if not chunk:
            raise ValueError("Tokenizer discarded the retrieval context")
        ids.extend(chunk)
    return ids


def retrieval_rows(
    tokenizer: Any, lengths: Sequence[int], count: int, seed: int
) -> Iterator[Row]:
    """Emit exact numbers of token IDs, including the complete chat wrapper."""
    if count < 1 or not lengths or len(set(lengths)) != len(lengths):
        raise ValueError("Use a positive count and distinct prompt lengths")
    marker = "[[INSERT_STATION_LOG]]"
    for index in range(count):
        # Varying the set of lengths must not change any other case's tag or log.
        rng = random.Random(f"{seed}:{index}")
        tag = f"{rng.getrandbits(128):032x}"
        content = (
            f"Archive tag: {tag}\n{marker}\n"
            "What was the archive tag at the beginning of the log? "
            "Return only the exact tag."
        )
        text = _render(tokenizer, [{"role": "user", "content": content}], False)
        if text.count(marker) != 1 or text.count(tag) != 1:
            raise ValueError("The local chat template must preserve the retrieval task")
        left, right = text.split(marker)
        prefix = _encode(tokenizer, left)
        suffix = _encode(tokenizer, right)
        if tokenizer.decode(prefix).count(tag) != 1 or not suffix:
            raise ValueError(
                "Tokenizer must preserve the archive tag and final question"
            )
        fixed = len(prefix) + len(suffix)
        if min(lengths) <= fixed:
            raise ValueError(
                f"Prompt length must exceed {fixed} template and task tokens"
            )
        log = _log_tokens(tokenizer, rng, max(lengths) - fixed)
        for length in lengths:
            # Slice only distractors. Never trim the tag, question or assistant
            # prefix, or decode and re-tokenize the result at a BPE boundary.
            yield {
                "id": f"retrieval-{seed}-{index}-{length}",
                "input_ids": prefix + log[: length - fixed] + suffix,
                "max_new": 1024,
            }


def _page_bytes(path: Path) -> bytes:
    """Bound large pages using a 32-pixel Qwen3.5 merged patch estimate."""
    from PIL import Image

    data = path.read_bytes()
    _, image = multimodal._decode(data)
    width, height = image.size
    cap = 2464
    if math.ceil(width / 32) * math.ceil(height / 32) <= cap:
        return data
    scale = min(1 / 32, math.sqrt(cap / (width * height)))
    grid = (int(width * scale), int(height * scale))
    if min(grid) < 1:
        raise ValueError(f"Page aspect ratio is too extreme: {path}")
    size = (32 * grid[0], 32 * grid[1])
    output = BytesIO()
    image.resize(size, Image.Resampling.LANCZOS).save(output, format="PNG")
    return output.getvalue()


def _pages(key: str, row: Row, base: Path, task: str) -> Row:
    paths = multimodal.image_files(row, base)
    if task == "qa":
        instruction = (
            "Answer using the following document pages. Identify the supporting "
            "pages, quote the relevant text verbatim and give a short explanation."
        )
        query = "Question: " + _field(row, "question")
    else:
        instruction = "Read these pages of a report in order."
        query = (
            "Summarize the report in about 550 words. Explain why the study was "
            "done, what it found and what it recommends."
        )
    result = multimodal.benchmark_row(key, query, [_page_bytes(p) for p in paths])
    marker = multimodal._IMAGE
    labeled = "".join(f"Page {i + 1}:\n{marker}\n" for i in range(len(paths)))
    result["text"] = result["text"].replace(
        marker * len(paths), f"{instruction}\n\n{labeled}\n", 1
    )
    result["max_new"] = 1024 if task == "qa" else 2048
    return result


def _local_rows(args: argparse.Namespace, tokenizer: Any) -> Iterator[Row]:
    family, task = args.family, args.task
    source = islice(json_rows([args.input]), args.limit)
    for i, row in enumerate(source):
        key = row.get("id", row.get("task_id", i))
        if type(key) not in (str, int) or not str(key).strip():
            raise ValueError(f"Invalid id in {args.input}, row {i}")
        key = f"{family}-{task}-{key}"
        try:
            if family == "pages":
                yield _pages(key, row, args.input.parent, task)
            else:
                messages = _messages(row, family, task)
                thinking = family == "short" or task == "qa-thinking"
                text = _render(tokenizer, messages, thinking)
                limit = {"qa-thinking": 3072, "tracking": 512}.get(task, 1024)
                yield {
                    "id": key,
                    "input_ids": _encode(tokenizer, text),
                    "max_new": 4096 if family == "short" else limit,
                }
        except ValueError as exc:
            raise ValueError(f"{args.input}, row {i}: {exc}") from exc


def _write(args: argparse.Namespace, rows: Iterator[Row]) -> None:
    if args.manifest is not None:
        prompt = args.output.resolve()
        manifest = args.manifest.resolve()
        if (
            prompt == manifest
            or prompt in manifest.parents
            or manifest in prompt.parents
        ):
            raise ValueError("Output and manifest must be separate files")
    seen = set()
    records = []
    with ExitStack() as stack:
        output = stack.enter_context(json_output(args.output))
        manifest_file = (
            stack.enter_context(json_output(args.manifest)) if args.manifest else None
        )
        for row in rows:
            if row["id"] in seen:
                raise ValueError(f"Duplicate prompt id: {row['id']}")
            seen.add(row["id"])
            body = request_body(row, row["max_new"])
            write_row(output, row)
            if manifest_file:
                records.append(
                    {
                        "id": row["id"],
                        "request_sha256": request_fingerprint(body),
                        "prompt_tokens": (
                            len(row["input_ids"]) if "input_ids" in row else None
                        ),
                        "images": len(row.get("image_data", [])),
                        "max_new": row["max_new"],
                    }
                )
        if not seen:
            raise ValueError("No prompts to write")
        if manifest_file:
            settings = {
                k: v
                for k, v in vars(args).items()
                if k not in ("input", "output", "tokenizer", "manifest")
            }
            json.dump(
                {"settings": settings, "requests": records}, manifest_file, indent=2
            )
            manifest_file.write("\n")
    print(json.dumps({"prompts": len(seen), "output": str(args.output)}))


def _length(value: str) -> int:
    return int(value[:-1]) * 1024 if value.lower().endswith("k") else int(value)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="family", required=True)
    short = sub.add_parser(
        "short", help="Local short questions or programming problems"
    )
    short.add_argument("--task", required=True, choices=tuple(_SHORT_FIELDS))
    long_text = sub.add_parser("long", help="Local long documents or conversations")
    long_text.add_argument("--task", required=True, choices=_LONG_TASKS)
    pages = sub.add_parser("pages", help="Local ordered PNG or JPEG document pages")
    pages.add_argument("--task", choices=("qa", "summary"), default="qa")
    retrieval = sub.add_parser(
        "retrieval", help="Exact-length synthetic string retrieval"
    )
    retrieval.add_argument(
        "--lengths",
        nargs="+",
        type=_length,
        default=_LENGTHS,
        help="Prompt token counts (default: 8K 32K 128K)",
    )
    retrieval.add_argument("--count", type=int, default=1, help="Cases per length")
    retrieval.add_argument("--seed", type=int, default=0)
    for command in (short, long_text, pages, retrieval):
        if command is not retrieval:
            command.add_argument(
                "--input", type=Path, required=True, help="Local JSONL"
            )
            command.add_argument("--limit", type=int, help="Use the first N rows")
        if command is not pages:
            command.add_argument(
                "--tokenizer",
                type=local_directory,
                required=True,
                help="Local tokenizer with a Qwen3.5 chat template",
            )
        command.add_argument(
            "--output", type=Path, required=True, help="New benchmark JSONL"
        )
        command.add_argument("--manifest", type=Path, help="New JSON request inventory")
    args = parser.parse_args(argv)
    if args.family != "retrieval" and args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    try:
        tokenizer = None if args.family == "pages" else _tokenizer(args.tokenizer)
        if args.family == "retrieval":
            rows = retrieval_rows(tokenizer, args.lengths, args.count, args.seed)
        else:
            rows = _local_rows(args, tokenizer)
        _write(args, rows)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
