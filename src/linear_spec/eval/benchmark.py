# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Greedy generation and streamed evaluation against the local SGLang server."""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

Row = dict[str, Any]
_IMAGE_SIGNATURES = {
    "data:image/png;base64": b"\x89PNG\r\n\x1a\n",
    "data:image/jpeg;base64": b"\xff\xd8\xff",
}


def _check_image(url: str) -> None:
    header, _, payload = url.partition(",")
    signature = _IMAGE_SIGNATURES.get(header)
    if signature is None or not payload:
        raise ValueError("Expected an inline PNG or JPEG data URL with a payload")
    try:
        data = base64.b64decode(payload, validate=True)
    except ValueError as exc:
        raise ValueError("Invalid base64 image data") from exc
    if not data.startswith(signature) or len(data) == len(signature):
        raise ValueError("Image data does not match the declared PNG or JPEG type")


def request_body(
    row: Row, limit: int, tokenizer: Any = None, thinking: bool = False
) -> Row:
    fields = [key for key in ("text", "input_ids", "conversations") if key in row]
    if len(fields) != 1:
        raise ValueError("Provide exactly one of text, input_ids or conversations")
    if "loss_mask" in row:
        raise ValueError(
            "Use prompt-only inputs, not a training sequence containing its response"
        )
    key = fields[0]
    value = row[key]
    if key == "conversations":
        if tokenizer is None:
            raise ValueError("Pass --tokenizer for conversations")
        value = tokenizer.apply_chat_template(
            value, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
        )
        key = "text"
    if key == "text" and (not isinstance(value, str) or not value.strip()):
        raise ValueError("Empty prompt")
    if key == "input_ids" and (
        not isinstance(value, list)
        or not value
        or any(type(i) is not int or i < 0 for i in value)
    ):
        raise ValueError("Expected a nonempty list of nonnegative token ids")
    length = row.get("max_new", limit)
    if type(length) is not int or length < 1:
        raise ValueError("max_new must be a positive integer")
    body = {
        key: value,
        "stream": True,
        "sampling_params": {"temperature": 0, "max_new_tokens": min(length, limit)},
    }
    images = row.get("image_data", [])
    if "image_data" in row and (
        key != "text"
        or not isinstance(images, list)
        or not images
        or not all(isinstance(image, str) for image in images)
    ):
        raise ValueError("Use rendered text and a list of inline PNG or JPEG data URLs")
    if key == "text" and value.count("<|image_pad|>") != len(images):
        raise ValueError("Expected one <|image_pad|> placeholder per inline image")
    if images:
        for image in images:
            _check_image(image)
        body["image_data"] = images
    return body


def request_fingerprint(body: Row) -> str:
    """Bind a saved completion to its effective inputs without saving the prompt."""
    payload = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_stream(
    lines: Iterable[bytes],
    start: float,
    clock: Callable[[], float] = time.perf_counter,
    keep: bool = False,
) -> Row:
    first = last = None
    meta: Row = {}
    tokens: list[int] = []
    text = ""
    count = 0
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        now = clock()
        event = json.loads(payload)
        if "error" in event:
            raise RuntimeError(f"SGLang stream error: {event['error']}")
        meta = event["meta_info"]
        n = meta["completion_tokens"]
        if type(n) is not int or n < count:
            raise ValueError("Nonmonotone stream completion count")
        if n == count:
            continue
        if first is None:
            first = now
            if n != 1:
                raise ValueError(
                    "The first stream event must contain the prefill token only"
                )
        last = now
        if keep:
            ids = event.get("output_ids") or []
            if len(ids) == n:
                tokens = ids
                text = event.get("text") or ""
            elif len(ids) == n - count:
                tokens.extend(ids)
                text += event.get("text") or ""
            else:
                raise ValueError("Missing token ids in SGLang stream")
        count = n
    else:
        raise ValueError("Truncated stream: missing [DONE]")
    finish = (meta.get("finish_reason") or {}).get("type")
    if first is None or last is None or finish not in ("stop", "length"):
        raise ValueError(f"No complete generation (finish={finish!r})")
    verifies = meta.get("spec_verify_ct", 0)
    if type(verifies) is not int or verifies < 0:
        raise ValueError("Invalid verification count")
    result = {
        "prompt_tokens": meta.get("prompt_tokens"),
        "completion_tokens": count,
        "verify_ct": verifies,
        "finish": finish,
        "ttft_s": first - start,
        "decode_s": last - first,
        "e2e_s": last - start,
    }
    if keep:
        result.update(text=text, output_ids=tokens)
    return result


def generate(job: tuple[str, Row], *, port: int, keep: bool) -> Row:
    key, body = job
    payload = json.dumps(body).encode()
    # A literal loopback address and HTTPConnection avoid proxy and redirect handling.
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=7200)
    try:
        start = time.perf_counter()
        conn.request("POST", "/generate", payload, {"Content-Type": "application/json"})
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(
                    f"Local /generate returned HTTP {response.status} for {key}"
                )
            return {"id": key, **read_stream(response, start, keep=keep)}
    finally:
        conn.close()


def summarize(rows: Sequence[Row], wall_s: float) -> Row:
    """Ratios of sums, not means of per-request ratios (paper Appendix C.2)."""
    if not rows or wall_s <= 0:
        raise ValueError("Expected measured requests and positive wall time")
    total = sum(r["completion_tokens"] for r in rows)
    rounds = sum(r["verify_ct"] for r in rows)
    if rounds and any(not r["verify_ct"] and r["completion_tokens"] > 1 for r in rows):
        raise ValueError(
            "Mixed plain and speculative results or missing verification counts"
        )
    seconds = sum(r["decode_s"] for r in rows)
    return {
        "requests": len(rows),
        "completion_tokens": total,
        "verify_ct": rounds,
        "al": total / rounds if rounds else None,
        "decode_tok_s": (total - len(rows)) / seconds if seconds else None,
        "mean_ttft_s": sum(r["ttft_s"] for r in rows) / len(rows),
        "wall_s": wall_s,
        "throughput_tok_s": total / wall_s,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompts", type=Path, help="Local JSONL prompt file")
    source.add_argument(
        "--prompt", help="One already-rendered text prompt; print completion"
    )
    p.add_argument(
        "--tokenizer", type=Path, help="Local Qwen3.5 tokenizer for conversations"
    )
    p.add_argument(
        "--thinking", action="store_true", help="Enable thinking in chat templates"
    )
    p.add_argument("--port", type=int, default=30000)
    p.add_argument("--max-new", type=int, default=4096)
    p.add_argument(
        "--warmup",
        type=int,
        default=0,
        help="Repeat the first prompt before measurement",
    )
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--out", type=Path, help="New JSONL file of request metrics")
    p.add_argument(
        "--save-generations",
        action="store_true",
        help="Include generated text and ids in --out",
    )
    args = p.parse_args()
    if (
        args.warmup < 0
        or min(args.concurrency, args.max_new) < 1
        or not 1 <= args.port <= 65535
    ):
        p.error("Invalid warmup, concurrency, token limit or port")
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            str(args.tokenizer.resolve(strict=True)),
            local_files_only=True,
            trust_remote_code=False,
        )
    if args.prompts:
        with args.prompts.open() as stream:
            prompts = [json.loads(line) for line in stream if line.strip()]
    else:
        prompts = [{"text": args.prompt}]
    jobs = [
        (str(r.get("id", i)), request_body(r, args.max_new, tokenizer, args.thinking))
        for i, r in enumerate(prompts)
    ]
    if not jobs or len({key for key, _ in jobs}) != len(jobs):
        p.error("Expected a nonempty set of prompts with unique ids")
    if args.out and args.out.exists():
        p.error("--out must not exist")
    if args.save_generations and not args.out:
        p.error("--save-generations requires --out")
    run = partial(
        generate, port=args.port, keep=args.save_generations or args.prompt is not None
    )
    for _ in range(args.warmup):
        run(jobs[0])
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        start = time.perf_counter()
        results = list(pool.map(run, jobs))
        wall = time.perf_counter() - start
    summary = summarize(results, wall)
    if args.out:
        with args.out.open("x") as output:
            # Do not charge prompt hashing to either serving or benchmark time.
            for result, (_, body) in zip(results, jobs, strict=True):
                if args.save_generations:
                    result["request_sha256"] = request_fingerprint(body)
                output.write(json.dumps(result, ensure_ascii=False) + "\n")
    if args.prompt is not None:
        summary["text"] = results[0]["text"]
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
