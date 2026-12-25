# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Build local, prompt-only workloads for linear_spec.eval.benchmark."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from array import array
from collections.abc import Iterator, Sequence
from contextlib import ExitStack
from io import BytesIO
from itertools import combinations, islice
from pathlib import Path
from typing import Any
from uuid import UUID

from ..data import multimodal, regen_filter
from ..data._io import json_output, json_rows, local_directory, Row, write_row
from .benchmark import request_body, request_fingerprint
from .score_metrics import METRICS, answer_key

_SHORT_FIELDS = {
    "gsm8k": "question",
    "gsm8k-boxed": "question",
    "math": "problem",
    "humaneval": "prompt",
    "mbpp": "text",
    "chat": "prompt",
}
_LONG_TASKS = (
    "qa",
    "qa-thinking",
    "summary",
    "code",
    "chat",
    "tracking",
    "mcq",
    "mcq-thinking",
    "uuid",
)
_LENGTHS = (8192, 32768, 131072)


def _tokenizer(path: Path) -> Any:
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        str(path), local_files_only=True, trust_remote_code=False
    )


def _field(row: Row, name: str) -> str:
    return multimodal._plain_text(row.get(name), name)


def _uuid_case(row: Row, index: int) -> Row:
    """Place 40 name/value pairs in local prose, then ask about 20 of them."""
    context = _field(row, "context")
    rng = random.Random(100 + index)
    names = [f"Station-{i:03d}" for i in rng.sample(range(1000), 40)]
    values = {name: str(UUID(int=rng.getrandbits(128), version=4)) for name in names}
    body = insert_facts(
        context, [f"The UUID for {n} is {values[n]}." for n in names], rng
    )
    asked = rng.sample(names, 20)
    prompt = (
        "Read the text.\n\n<text>\n" + body + "\n</text>\n\n"
        "Copy the UUID for each name below exactly, one line per name in the "
        "format 'Name: UUID'.\n" + "\n".join(asked)
    )
    return {"prompt": prompt, "answers": {name: values[name] for name in asked}}


def insert_facts(context: str, facts: list[str], rng: random.Random) -> str:
    """Keep assignment order even when several depths hit the same sentence."""
    positions = sorted(rng.uniform(0.02, 0.98) for _ in facts)
    pieces = []
    start = 0
    for fact, depth in zip(facts, positions, strict=True):
        cut = max(start, int(depth * len(context)))
        end = context.find(". ", cut, cut + 400)
        if end >= 0:
            cut = end + 2
        pieces.extend((context[start:cut], f" {fact} "))
        start = cut
    pieces.append(context[start:])
    return "".join(pieces)


def _messages(row: Row, family: str, task: str) -> list[Row]:
    if family == "short":
        prompt = _field(row, _SHORT_FIELDS[task])
        if task == "gsm8k-boxed":
            prompt += "\nReason step by step. Put your final answer in \\boxed{}."
        elif task == "humaneval":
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
    elif task in ("tracking", "uuid"):
        prompt = _field(row, "prompt")
    else:
        context = _field(row, "context")
        if task in ("mcq", "mcq-thinking"):
            choices = "\n".join(f"{c}. {_field(row, 'choice_' + c)}" for c in "ABCD")
            prompt = (
                "Read the passage and answer the question.\n\n"
                f"<text>\n{context}\n</text>\n\nQuestion: {_field(row, 'question')}\n\n"
                f"{choices}\n\nExplain your reasoning step by step, quoting the "
                "relevant passages. Write only the final letter on the last line."
            )
        elif task == "summary":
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
    """Emit prompt-only rows, including the complete chat wrapper."""
    for prompt, _ in _retrieval_cases(tokenizer, lengths, count, seed):
        yield prompt


def _retrieval_cases(
    tokenizer: Any, lengths: Sequence[int], count: int, seed: int
) -> Iterator[tuple[Row, Row]]:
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
            }, {"answer": tag}


def fit_image(data: bytes, cap: int, *, upscale: bool = False) -> tuple[bytes, int]:
    """Return the capped page and its estimated count of merged 32px patches."""
    from PIL import Image

    _, image = multimodal._decode(data)
    width, height = image.size
    tokens = math.ceil(width / 32) * math.ceil(height / 32)
    if not upscale and tokens <= cap:
        return data, tokens
    scale = math.sqrt(cap / (width * height))
    if not upscale:
        scale = min(1 / 32, scale)
    cols, rows = int(width * scale), int(height * scale)
    if min(cols, rows) < 1 or cols * rows > cap:
        raise ValueError("Page aspect ratio is too extreme for the image budget")
    output = BytesIO()
    image.resize((32 * cols, 32 * rows), Image.Resampling.LANCZOS).save(
        output, format="PNG"
    )
    return output.getvalue(), cols * rows


def page_row(
    key: str,
    row: Row,
    images: Sequence[bytes],
    task: str,
    *,
    labels: Sequence[str] | None = None,
) -> Row:
    """Interleave labels with already fitted pages, keeping the question last."""
    if task == "qa":
        instruction = (
            "Answer using the following document pages. Identify the supporting "
            "pages, quote the relevant text verbatim and give a short explanation."
        )
        query = "Question: " + _field(row, "question")
    elif task == "docvqa":
        instruction = (
            "Find the page containing the answer. Give its number, quote the "
            "supporting text, then give your answer and explain it briefly."
        )
        query = "Question: " + _field(row, "question")
    else:
        instruction = "Read these pages of a report in order."
        query = (
            "Summarize the report in about 550 words. Explain why the study was "
            "done, what it found and what it recommends."
        )
    if labels is None:
        labels = [f"Page {i + 1}" for i in range(len(images))]
    if not images or len(labels) != len(images):
        raise ValueError("Expected one label per document page")
    result = multimodal.benchmark_row(key, query, images)
    marker = multimodal._IMAGE
    labeled = "".join(
        f"{multimodal._plain_text(label, 'label')}:\n{marker}\n" for label in labels
    )
    result["text"] = result["text"].replace(
        marker * len(images), f"{instruction}\n\n{labeled}\n", 1
    )
    result["max_new"] = 2048 if task == "summary" else 1024
    return result


def _local_rows(args: argparse.Namespace, tokenizer: Any) -> Iterator[tuple[Row, Row]]:
    family, task = args.family, args.task
    source = islice(json_rows([args.input]), args.limit)
    for i, row in enumerate(source):
        key = row.get("id", row.get("task_id", i))
        if type(key) not in (str, int) or not str(key).strip():
            raise ValueError(f"Invalid id in {args.input}, row {i}")
        key = f"{family}-{task}-{key}"
        try:
            if family == "pages":
                paths = multimodal.image_files(row, args.input.parent)
                cap = 1024 if task == "docvqa" else 2464
                images = [fit_image(path.read_bytes(), cap)[0] for path in paths]
                yield page_row(key, row, images, task), row
            else:
                if task == "uuid":
                    row = _uuid_case(row, i)
                messages = _messages(row, family, task)
                thinking = family == "short" or task.endswith("-thinking")
                text = _render(tokenizer, messages, thinking)
                limit = {
                    "qa-thinking": 3072,
                    "mcq-thinking": 3072,
                    "tracking": 512,
                }.get(task, 1024)
                yield {
                    "id": key,
                    "input_ids": _encode(tokenizer, text),
                    "max_new": 4096 if family == "short" else limit,
                }, row
        except ValueError as exc:
            raise ValueError(f"{args.input}, row {i}: {exc}") from exc


def write_cases(args: argparse.Namespace, rows: Iterator[tuple[Row, Row]]) -> None:
    """Publish validated requests and optional sidecars for both preparation CLIs."""
    paths = [p.resolve() for p in (args.output, args.manifest, args.references) if p]
    for a, b in combinations(paths, 2):
        if a == b or a in b.parents or b in a.parents:
            raise ValueError("Output, manifest and references must be separate files")
    task = "retrieval" if args.family == "retrieval" else f"{args.family}-{args.task}"
    if args.references and task not in METRICS:
        raise ValueError(f"No scoring policy for {task}; omit --references")
    seen = set()
    fingerprints = set()
    records = []
    with ExitStack() as stack:
        output = stack.enter_context(json_output(args.output))
        manifest_file = (
            stack.enter_context(json_output(args.manifest)) if args.manifest else None
        )
        references = (
            stack.enter_context(json_output(args.references))
            if args.references
            else None
        )
        for row, source in rows:
            if row["id"] in seen:
                raise ValueError(f"Duplicate prompt id: {row['id']}")
            seen.add(row["id"])
            body = request_body(row, row["max_new"])
            write_row(output, row)
            if not (manifest_file or references):
                continue
            digest = request_fingerprint(body)
            if references:
                if digest in fingerprints:
                    raise ValueError(f"{row['id']}: duplicate rendered request")
                fingerprints.add(digest)
                try:
                    gold = answer_key(task, source)
                except ValueError as exc:
                    raise ValueError(f"{row['id']}: {exc}") from exc
                write_row(
                    references,
                    {"id": row["id"], "request_sha256": digest, "task": task, **gold},
                )
            if manifest_file:
                records.append(
                    {
                        "id": row["id"],
                        "request_sha256": digest,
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
                if not isinstance(v, Path)
                and k not in ("input", "output", "tokenizer", "manifest", "references")
            }
            json.dump(
                {"settings": settings, "requests": records}, manifest_file, indent=2
            )
            manifest_file.write("\n")
    print(json.dumps({"prompts": len(seen), "output": str(args.output)}))


def _validate_held_out(row: Row) -> None:
    regen_filter.validate(row)
    if "image_data" in row or "images" in row:
        raise ValueError("Expected text-only evaluation rows")
    if 1 not in row["loss_mask"]:
        raise ValueError("Expected loss_mask to mark a response")


def _write_held_out(source: Path, output: Path) -> dict[str, int]:
    """Write distinct text prompts for timing in first-seen order."""
    seen: set[bytes] = set()
    total = 0
    with json_output(output) as out:
        for row in json_rows([source], _validate_held_out):
            total += 1
            prompt = row["input_ids"][: row["loss_mask"].index(1)]
            # Keep exact prefixes without retaining a Python int per token.
            key = array("Q", prompt).tobytes()
            if key in seen:
                continue
            seen.add(key)
            write_row(out, {"input_ids": prompt})
        if not total:
            raise ValueError("No held-out rows to convert")
    return {
        "input_rows": total,
        "duplicates_removed": total - len(seen),
        "unique_prompts": len(seen),
    }


def _length(value: str) -> int:
    return int(value[:-1]) * 1024 if value.lower().endswith("k") else int(value)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="family", required=True)
    held_out = sub.add_parser(
        "held-out", help="Extract unique prompts from labeled text rows"
    )
    held_out.add_argument(
        "--input", type=Path, required=True, help="JSONL: input_ids, loss_mask"
    )
    held_out.add_argument(
        "--output", type=Path, required=True, help="New prompt-only JSONL"
    )
    short = sub.add_parser(
        "short", help="Local short questions or programming problems"
    )
    short.add_argument("--task", required=True, choices=tuple(_SHORT_FIELDS))
    long_text = sub.add_parser("long", help="Local long documents or conversations")
    long_text.add_argument("--task", required=True, choices=_LONG_TASKS)
    pages = sub.add_parser("pages", help="Local ordered PNG or JPEG document pages")
    pages.add_argument("--task", choices=("qa", "summary", "docvqa"), default="qa")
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
        command.add_argument(
            "--references",
            type=Path,
            help="New private answer JSONL for linear_spec.eval.score",
        )
    args = parser.parse_args(argv)
    limit = getattr(args, "limit", None)
    if limit is not None and limit < 1:
        parser.error("--limit must be positive")
    try:
        if args.family == "held-out":
            print(json.dumps(_write_held_out(args.input, args.output)))
            return
        tokenizer = None if args.family == "pages" else _tokenizer(args.tokenizer)
        if args.family == "retrieval":
            rows = _retrieval_cases(tokenizer, args.lengths, args.count, args.seed)
        else:
            rows = _local_rows(args, tokenizer)
        write_cases(args, rows)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
