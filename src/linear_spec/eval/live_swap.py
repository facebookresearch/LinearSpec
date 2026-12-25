# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Measure paired recurrent-state interventions in a dedicated local 4B worker."""

from __future__ import annotations

import argparse
import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from ..data._io import json_output, json_rows, write_row
from ..runtime.live_pairs import prompt_key
from . import benchmark, sweep

ARMS = ("control", "recurrent")


def plan(rows: list[dict], limit: int, context: int) -> tuple[list[dict], list[dict]]:
    if not rows or len(rows) % 2 or limit < 2:
        raise ValueError(
            "Supply adjacent pairs of tokenized prompts and at least two new tokens"
        )
    jobs, keys, pairs = [], set(), []
    for row in rows:
        body = benchmark.request_body(row, limit)
        n = body["sampling_params"]["max_new_tokens"]
        if (
            "input_ids" not in body
            or n < 2
            or len(body["input_ids"]) + n + 16 > context
        ):
            raise ValueError(
                "Use token IDs only; leave room for the completion and one verification block"
            )
        if max(body["input_ids"]) >= 248320:
            raise ValueError("Input ID outside the 4B vocabulary")
        key = prompt_key(body["input_ids"])
        if key in keys:
            raise ValueError("Do not reuse a prompt in a pair or across pairs")
        keys.add(key)
        jobs.append(body)
        if len(jobs) % 2 == 0:
            pairs.append(
                {
                    "prompts": [prompt_key(b["input_ids"]) for b in jobs[-2:]],
                    **{arm: [uuid.uuid4().hex, uuid.uuid4().hex] for arm in ARMS},
                }
            )
    return jobs, pairs


def report(results: list[dict], trace: Path) -> dict:
    counts = [{arm: [0, 0] for arm in ARMS} for _ in results]
    for line in trace.read_text().splitlines():
        index, arm, size, swapped = json.loads(line)
        if (
            type(index) is not int
            or not 0 <= index < len(results)
            or arm not in ARMS
            or size not in (1, 2)
            or swapped is not (arm == "recurrent" and size == 2)
        ):
            raise ValueError("Inconsistent paired replay trace")
        counts[index][arm][size - 1] += 1
    # No overlap means no experiment. Retain and label the failed pairs rather
    # than dropping them and calculating an apparently valid pooled effect.
    inactive = [i for i, c in enumerate(counts) if not all(c[arm][1] for arm in ARMS)]
    summary = {
        "pairs": len(results),
        "no_overlap": inactive,
        "round_counts": counts,
        "pointer": "on",
        "protocol": "live_recurrent_only",
        "arms": {},
    }
    for arm in ARMS:
        rows = [r for result in results for r in result[arm]]
        total = sum(row["completion_tokens"] for row in rows)
        verifies = sum(row["verify_ct"] for row in rows)
        if any(not r["verify_ct"] and r["completion_tokens"] > 1 for r in rows):
            raise ValueError("Missing speculative verification counts")
        summary["arms"][arm] = {
            "tokens": total,
            "verifications": verifies,
            "al": total / verifies if verifies else None,
            "paired_rounds": sum(c[arm][1] for c in counts),
            "solo_rounds": sum(c[arm][0] for c in counts),
        }
    summary["matching_completions"] = sum(
        a["output_ids"] == b["output_ids"] and a["finish"] == b["finish"]
        for result in results
        for a, b in zip(result["control"], result["recurrent"], strict=True)
    )
    arms = summary["arms"]
    comparable = (
        not inactive
        and summary["matching_completions"] == 2 * len(results)
        and all(arms[arm]["al"] is not None for arm in ARMS)
    )
    summary["al_change_pct"] = (
        100 * (arms["recurrent"]["al"] / arms["control"]["al"] - 1)
        if comparable
        else None
    )
    return summary


def run(args: argparse.Namespace) -> dict:
    jobs, pairs = plan(
        list(json_rows([args.prompts])), args.max_new, args.context_length
    )
    args.head_backend, args.multimodal, args.stub = "persistent", False, None
    results = []
    with TemporaryDirectory(prefix="linear-spec-pairs-") as scratch:
        path = Path(scratch) / "plan.json"
        path.write_text(json.dumps(pairs))
        launch = {
            "method": "linearspec",
            "max_running_requests": 2,
            "batched": False,
            "context_length": args.context_length,
            "pair_plan": path,
        }
        with (
            ThreadPoolExecutor(max_workers=2) as pool,
            sweep._server(args, launch) as server,
        ):
            for i, pair in enumerate(pairs):
                result = {}
                # The two prompts are submitted together. Drain both completions
                # before moving to another pair. Alternate which arm goes first.
                for arm in (ARMS if i % 2 == 0 else ARMS[::-1]):
                    requests = [
                        (str(2 * i + j), {**jobs[2 * i + j], "rid": rid})
                        for j, rid in enumerate(pair[arm])
                    ]
                    outputs, _ = sweep._measure(pool, server, requests, 0)
                    result[arm] = outputs
                results.append(result)
        return report(results, path.with_suffix(".rounds"))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "draft", "token-rank", "prompts", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--context-length", type=int, default=40960)
    p.add_argument("--max-new", type=int, default=256)
    p.add_argument("--mem-fraction-static", type=float, default=0.75)
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--startup-timeout", type=int, default=900)
    p.add_argument("--memory-efficient", action="store_true")
    args = p.parse_args()
    if (
        args.startup_timeout <= 0
        or not 0 <= args.port <= 65535
        or not 0 < args.mem_fraction_static < 1
    ):
        p.error("Invalid timeout, port or memory fraction")
    with json_output(args.out) as dst:
        summary = run(args)
        write_row(dst, summary)
    print(json.dumps(summary, indent=2))
    if summary["no_overlap"]:
        raise SystemExit(
            "Some pairs never overlapped in both arms. Inspect no_overlap and use longer responses."
        )
    if summary["al_change_pct"] is None:
        raise SystemExit(
            "Outputs differ or verification counts are missing; no matched AL comparison."
        )


if __name__ == "__main__":
    main()
