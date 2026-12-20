# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Run the same rendered requests on two already running loopback servers."""

from __future__ import annotations

import argparse
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

from ..data._io import fresh_output, json_rows
from .benchmark import generate, request_body, request_fingerprint


class Endpoint(NamedTuple):
    name: str
    port: int


def _endpoint(value: str) -> Endpoint:
    name, _, port = value.partition(":")
    if (
        not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,47}", name)
        or not re.fullmatch(r"[0-9]{1,5}", port)
        or not 1 <= int(port) <= 65535
    ):
        raise argparse.ArgumentTypeError(
            "Expected METHOD:PORT, for example plain:30000"
        )
    return Endpoint(name, int(port))


def run(
    endpoints: tuple[Endpoint, Endpoint],
    prompts: Path,
    output: Path,
    *,
    runs: int,
    warmup: int,
    max_new: int,
    seed: int,
) -> dict:
    """Pair at request granularity; the next pair waits for both prior completions."""
    a, b = endpoints
    if a.name.casefold() == b.name.casefold() or a.port == b.port:
        raise ValueError("Use distinct method names and ports")
    if runs < 1 or warmup < 0 or max_new < 2:
        raise ValueError("Need at least one run, nonnegative warmup and --max-new >= 2")
    jobs = []
    seen = set()
    fingerprints = set()
    for i, row in enumerate(json_rows([prompts])):
        raw_key = row.get("id", i)
        if type(raw_key) not in (str, int):
            raise ValueError("Expected string or integer request ids")
        key = str(raw_key)
        if not key.strip() or key in seen:
            raise ValueError(f"Expected unique request ids, got {key!r}")
        seen.add(key)
        body = request_body(row, max_new)
        if body["sampling_params"]["max_new_tokens"] < 2:
            raise ValueError(
                f"{key}: need at least two tokens for a decode measurement"
            )
        digest = request_fingerprint(body)
        if digest in fingerprints:
            raise ValueError(
                f"{key}: duplicate rendered request; use --runs for repeats"
            )
        fingerprints.add(digest)
        jobs.append((key, body, digest))
    if not jobs:
        raise ValueError("No prompts")

    # Order is generated once per run and applied to both methods. No server
    # startup, input rendering, warmup or writing enters per-request timings.
    manifest = {
        "methods": {e.name: e.port for e in endpoints},
        "prompts": len(jobs),
        "max_new": max_new,
        "warmup_per_run": warmup,
        "seed": seed,
        "runs": [],
    }
    with fresh_output(output) as staged, ThreadPoolExecutor(max_workers=2) as pool:
        staged.mkdir()
        for index in range(runs):
            order = list(range(len(jobs)))
            random.Random(seed + index).shuffle(order)
            names = [f"{e.name}-{index:03d}.jsonl" for e in endpoints]
            with (
                (staged / names[0]).open("x", encoding="utf-8") as left,
                (staged / names[1]).open("x", encoding="utf-8") as right,
            ):
                for i in range(-warmup, len(order)):
                    job_index = order[i if i >= 0 else (i + warmup) % len(order)]
                    key, body, digest = jobs[job_index]
                    requests = [
                        pool.submit(generate, (key, body), port=e.port, keep=i >= 0)
                        for e in endpoints
                    ]
                    first, second = (future.result() for future in requests)
                    if i < 0:
                        continue
                    if min(first["completion_tokens"], second["completion_tokens"]) < 2:
                        raise ValueError(
                            f"{key}: at least one response has no measurable decode interval"
                        )
                    if first["prompt_tokens"] != second["prompt_tokens"]:
                        raise ValueError(
                            f"{key}: the servers counted different prompt lengths"
                        )
                    for row, out in ((first, left), (second, right)):
                        row["request_sha256"] = digest
                        out.write(json.dumps(row, ensure_ascii=False) + "\n")
            manifest["runs"].append({"index": index, "files": names})
        (staged / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--servers", nargs=2, type=_endpoint, required=True, metavar="METHOD:PORT"
    )
    parser.add_argument(
        "--prompts",
        type=Path,
        required=True,
        help="Rendered text, token IDs or inline pages (JSONL)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for both methods' outputs, including generated text and IDs",
    )
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--max-new", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        report = run(
            tuple(args.servers),
            args.prompts,
            args.output,
            runs=args.runs,
            warmup=args.warmup,
            max_new=args.max_new,
            seed=args.seed,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
