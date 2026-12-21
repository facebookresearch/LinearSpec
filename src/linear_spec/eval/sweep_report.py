# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Validate matched sweep cells and publish aggregate measurements only."""

from __future__ import annotations

import csv
import json
import math
from array import array
from pathlib import Path
from typing import NamedTuple

from . import benchmark
from .benchmark import Row

Job = tuple[str, Row]


class Completion(NamedTuple):
    prompt_tokens: int
    finish: str
    tokens: array


class Reference(NamedTuple):
    summary: Row
    completions: list[Completion]


def _positive(value: object) -> bool:
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def _check(job: Job, row: Row, method: str, context: int) -> Completion:
    key, body = job
    if row.get("id") != key:
        raise ValueError("Missing or reordered benchmark result")
    prompt = row.get("prompt_tokens")
    cap = body["sampling_params"]["max_new_tokens"]
    if (
        type(prompt) is not int
        or prompt < 1
        or ("input_ids" in body and prompt != len(body["input_ids"]))
        or prompt + cap > context
    ):
        raise ValueError("Invalid prompt length or insufficient context for output cap")
    n, ids, finish = (
        row.get("completion_tokens"),
        row.get("output_ids"),
        row.get("finish"),
    )
    if (
        type(n) is not int
        or not 1 <= n <= cap
        or not isinstance(ids, list)
        or len(ids) != n
        or any(type(i) is not int or i < 0 for i in ids)
        or finish not in ("stop", "length")
        or (finish == "length" and n != cap)
    ):
        raise ValueError("Invalid completion, token count or unexpected length cap")
    v = row.get("verify_ct")
    if type(v) is not int or not 0 <= v < n or (v > 0) != (method != "plain" and n > 1):
        raise ValueError(f"Invalid verify_ct for {method}")
    ttft, decode, e2e = (row.get(k) for k in ("ttft_s", "decode_s", "e2e_s"))
    if (
        not _positive(ttft)
        or not _positive(e2e)
        or (
            not _positive(decode)
            if n > 1
            else type(decode) not in (float, int) or decode != 0
        )
        or not math.isclose(ttft + decode, e2e, rel_tol=1e-7, abs_tol=1e-9)
    ):
        raise ValueError("Invalid benchmark timing")
    return Completion(prompt, finish, array("I", ids))


def summarize(
    cell: Row,
    jobs: list[Job],
    runs: list[tuple[list[Row], float]],
    reference: Reference | None,
) -> Reference:
    """Pool a single workload, never mixing contexts, concurrency or methods."""
    method, concurrency = cell["method"], cell["concurrency"]
    rows, completions = [], []
    for results, wall in runs:
        if not _positive(wall) or len(results) != len(jobs):
            raise ValueError("Incomplete run or invalid wall time")
        for job, row in zip(jobs, results, strict=True):
            completions.append(_check(job, row, method, cell["context_length"]))
        if (
            max(r["e2e_s"] for r in results) > wall
            or sum(r["e2e_s"] for r in results) > concurrency * wall
        ):
            raise ValueError("Request timings exceed measured wall time")
        rows.extend(results)
    if not rows or len(runs) != cell["runs"]:
        raise ValueError("Missing measurements")
    lengths = [c.prompt_tokens for c in completions]
    if lengths != lengths[: len(jobs)] * len(runs):
        raise ValueError("Prompt lengths changed between repeats")
    summary = {
        **cell,
        **benchmark.summarize(rows, sum(wall for _, wall in runs)),
        "prompt_tokens_min": min(lengths),
        "prompt_tokens_max": max(lengths),
        "length_finishes": sum(c.finish == "length" for c in completions),
        "single_token": sum(len(c.tokens) == 1 for c in completions),
        "mean_e2e_s": sum(r["e2e_s"] for r in rows) / len(rows),
        "matched": None,
        "different": None,
        "decode_speedup": None,
        "throughput_speedup": None,
        "al_ratio": None,
    }
    # Overlapping request times are not elapsed serving time.
    if concurrency > 1:
        summary["decode_tok_s"] = None
    if reference is None:
        if method != cell["baseline"]:
            raise ValueError("Missing baseline")
    else:
        base, expected = reference
        if base["method"] != cell["baseline"] or any(
            value != base[k]
            for k, value in cell.items()
            if k not in ("method", "batched")
        ):
            raise ValueError("Incomparable baseline cell")
        if lengths != [c.prompt_tokens for c in expected]:
            raise ValueError("Prompt lengths differ from baseline")
        matched = sum(a == b for a, b in zip(completions, expected, strict=True))
        summary.update(matched=matched, different=len(rows) - matched)
        # Never claim a speedup for different greedy outputs or finish reasons.
        if not summary["different"]:
            for metric, ratio in (
                ("decode_tok_s", "decode_speedup"),
                ("throughput_tok_s", "throughput_speedup"),
                ("al", "al_ratio"),
            ):
                if summary[metric] and base[metric]:
                    summary[ratio] = summary[metric] / base[metric]
    return Reference(summary, completions)


def write_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as out:
        print(json.dumps(value, indent=2, allow_nan=False), file=out)


def write_tables(output: Path, rows: list[Row]) -> None:
    write_json(output / "results.json", rows)
    with (output / "results.csv").open("x", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    columns = {
        "task": "Task",
        "length": "Label",
        "context_length": "Context",
        "concurrency": "Clients",
        "method": "Method",
        "requests": "N",
        "prompt_tokens_min": "Min input",
        "prompt_tokens_max": "Max input",
        "length_finishes": "Capped outputs",
        "matched": "Matched",
        "al": "AL",
        "al_ratio": "AL ×",
        "mean_ttft_s": "TTFT (s)",
        "decode_tok_s": "Decode tok/s",
        "decode_speedup": "Decode ×",
        "throughput_tok_s": "Wall tok/s",
        "throughput_speedup": "Wall ×",
    }

    def display(value: object) -> str:
        if value is None:
            return "—"
        return f"{value:.4g}" if isinstance(value, float) else str(value)

    with (output / "results.md").open("x", encoding="utf-8") as out:
        print(f"# Local measurements ({rows[0]['input_type']} inputs)\n", file=out)
        print(
            f"Ratios (×) and exact matches are against **{rows[0]['baseline']}** at the same settings. "
            "No ratios for mismatches. Decode speed is batch-one only.\n",
            file=out,
        )
        print("| " + " | ".join(columns.values()) + " |", file=out)
        print("|" + " --- |" * len(columns), file=out)
        for row in rows:
            print("| " + " | ".join(display(row[k]) for k in columns) + " |", file=out)
