# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Report batch-one speed and greedy parity from matched --save-generations runs."""

from __future__ import annotations

import argparse
import json
import math
from array import array
from collections import Counter, defaultdict
from collections.abc import Iterable
from itertools import combinations
from pathlib import Path
from statistics import geometric_mean
from typing import NamedTuple

from linear_spec.eval import parity

if __package__:
    from .compare import interval, prompt_draws
else:  # python scripts/eval/report.py
    from compare import interval, prompt_draws


class Totals(NamedTuple):
    requests: int
    completion_tokens: int
    verify_ct: int
    ttft_s: float
    decode_s: float
    e2e_s: float
    stops: int

    @property
    def decode_tok_s(self) -> float:
        return (self.completion_tokens - self.requests) / self.decode_s

    @property
    def al(self) -> float | None:
        return self.completion_tokens / self.verify_ct if self.verify_ct else None

    def summary(self) -> dict:
        return {
            "requests": self.requests,
            "completion_tokens": self.completion_tokens,
            "verify_ct": self.verify_ct,
            "al": self.al,
            "decode_s": self.decode_s,
            "decode_tok_s": self.decode_tok_s,
            "mean_ttft_s": self.ttft_s / self.requests,
            "e2e_s": self.e2e_s,
            "mean_e2e_s": self.e2e_s / self.requests,
            "finish_counts": {"stop": self.stops, "length": self.requests - self.stops},
        }


def total(rows: Iterable[Totals]) -> Totals:
    return Totals(*map(sum, zip(*rows)))


class Result(NamedTuple):
    stats: Totals
    tokens: array


Run = list[Result]


def measurement(row: dict, where: str) -> Totals:
    n = row["completion_tokens"]
    if n < 2:
        raise ValueError(f"{where}: need at least two tokens to measure decode speed")
    verifies = row.get("verify_ct")
    if type(verifies) is not int or not 0 <= verifies < n:
        raise ValueError(f"{where}: invalid or missing verify_ct")
    for field in ("ttft_s", "decode_s", "e2e_s"):
        value = row.get(field)
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{where}: expected finite positive {field}")
    ttft, decode, e2e = row["ttft_s"], row["decode_s"], row["e2e_s"]
    if not math.isclose(ttft + decode, e2e, rel_tol=1e-7, abs_tol=1e-9):
        raise ValueError(f"{where}: e2e_s must equal ttft_s + decode_s")
    return Totals(1, n, verifies, ttft, decode, e2e, int(row["finish"] == "stop"))


def load(methods: dict[str, list[Path]]) -> dict[str, list[Run]]:
    """Validate every observation against one canonical set, not just its run mate."""
    if len(methods) < 2 or len({len(paths) for paths in methods.values()}) != 1:
        raise ValueError("Need at least two methods with equal numbers of runs")
    expected = None
    seen_files = set()
    data = {}
    for label, paths in methods.items():
        if not label.strip() or not paths:
            raise ValueError("Expected nonempty method labels and at least one run")
        runs = []
        for path in paths:
            info = path.stat()
            identity = (info.st_dev, info.st_ino)
            if identity in seen_files:
                raise ValueError(f"{path}: do not reuse a run file")
            seen_files.add(identity)
            rows = parity.read(
                path
            )  # Validates ids, token arrays, hashes and finishes.
            requests = {}
            run = []
            for key in sorted(rows):
                row = rows[key]
                if not key.strip() or "request_sha256" not in row:
                    raise ValueError(f"{path}: missing request id or fingerprint")
                requests[key] = (row["request_sha256"], row["prompt_tokens"])
                stats = measurement(row, f"{path}: {key}")
                # Keep only token ids for exact comparisons, never generated text.
                run.append(Result(stats, array("I", row["output_ids"])))
            if expected is None:
                if len({digest for digest, _ in requests.values()}) != len(requests):
                    raise ValueError(
                        f"{path}: repeated request fingerprint under different ids; "
                        "supply repeated measurements as separate run files"
                    )
                expected = requests
            elif requests.keys() != expected.keys():
                raise ValueError(f"{path}: request ids do not match the first run")
            elif requests != expected:
                raise ValueError(
                    f"{path}: request fingerprints or prompt lengths differ"
                )
            runs.append(run)
        speculative = {r.stats.verify_ct > 0 for run in runs for r in run}
        if len(speculative) != 1:
            raise ValueError(f"{label}: mixed plain and speculative verify_ct values")
        if label == "plain" and True in speculative:
            raise ValueError("plain requires zero verify_ct")
        if (
            label in ("linearspec", "dflash", "dspark", "stock-dflash")
            and False in speculative
        ):
            raise ValueError(f"{label} requires positive verify_ct")
        data[label] = runs
    return data


def parity_counts(left: list[Run], right: list[Run]) -> dict:
    """Compare corresponding runs; count a shorter prefix at its first missing slot."""
    first = Counter()
    different_prompts = set()
    finish_only = different_finish = different_length = 0
    for a, b in zip(left, right, strict=True):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            changed = x.stats.stops != y.stats.stops
            different_finish += changed
            if x.tokens == y.tokens:
                if not changed:
                    continue
                finish_only += 1
            else:
                different_length += len(x.tokens) != len(y.tokens)
                index = next(
                    (j for j, (u, v) in enumerate(zip(x.tokens, y.tokens)) if u != v),
                    min(len(x.tokens), len(y.tokens)),
                )
                first[index] += 1
            different_prompts.add(i)
    requests = len(left) * len(left[0])
    different = first.total() + finish_only
    return {
        "requests": requests,
        "matched": requests - different,
        "different": different,
        "prompts_with_differences": len(different_prompts),
        "token_mismatches": first.total(),
        "length_mismatches": different_length,
        "finish_mismatches": different_finish,
        "finish_only": finish_only,
        "first_mismatch_index_counts": dict(sorted(first.items())),
    }


class Estimate(NamedTuple):
    pooled: Totals
    slot_geomean: float


def estimate(slots: list[Totals]) -> Estimate:
    return Estimate(total(slots), geometric_mean(s.decode_tok_s for s in slots))


def effects(left: Estimate, right: Estimate) -> dict:
    a, b = left.pooled, right.pooled
    return {
        "relative_decode_speed_pct": 100 * (b.decode_tok_s / a.decode_tok_s - 1),
        "geomean_relative_decode_speed_pct": 100
        * (right.slot_geomean / left.slot_geomean - 1),
        "e2e_time_reduction_pct": 100 * (1 - b.e2e_s / a.e2e_s),
        "relative_al_pct": 100 * (b.al / a.al - 1) if a.al and b.al else None,
    }


def report(methods: dict[str, list[Path]], seed: int = 0, draws: int = 2000) -> dict:
    if draws < 2:
        raise ValueError("Expected at least two bootstrap draws")
    data = load(methods)
    runs = next(iter(data.values()))
    n = len(runs[0])
    pairs = list(combinations(data, 2))
    summaries, points = {}, {}
    warnings = []
    for name, group in data.items():
        slots = [total(row.stats for row in run) for run in group]
        point = points[name] = estimate(slots)
        summaries[name] = {
            **point.pooled.summary(),
            "by_run": [slot.summary() for slot in slots],
        }
        if len(group) > 1:
            repeat = parity_counts([group[0]] * (len(group) - 1), group[1:])
            summaries[name]["repeat_parity_vs_first"] = repeat
            if repeat["different"]:
                warnings.append(
                    f"{name}: outputs or finish reasons changed between runs."
                )

    # Draw once per replicate. Every slot of every method uses the same indices.
    samples = {pair: defaultdict(list) for pair in pairs}
    if n == 1:
        warnings.append("One prompt: no prompt-sampling interval can be estimated.")
    else:
        for indices in prompt_draws(range(n), seed, draws):
            sampled = {
                name: estimate([total(run[i].stats for i in indices) for run in group])
                for name, group in data.items()
            }
            for a, b in pairs:
                for metric, value in effects(sampled[a], sampled[b]).items():
                    if value is not None:
                        samples[a, b][metric].append(value)

    comparisons = []
    for a, b in pairs:
        values = effects(points[a], points[b])
        parity_result = parity_counts(data[a], data[b])
        if parity_result["different"]:
            warnings.append(
                f"{b} vs {a}: outputs or finish reasons differ; timing includes all requests."
            )
        comparisons.append(
            {
                "baseline": a,
                "candidate": b,
                **values,
                "paired_95pct_intervals": {
                    key: interval(samples[a, b][key]) if key in samples[a, b] else None
                    for key in values
                },
                "parity": parity_result,
            }
        )
    return {
        "prompts": n,
        "runs": len(runs),
        "bootstrap": {"unit": "prompt", "draws": draws if n > 1 else 0, "seed": seed},
        "methods": summaries,
        "comparisons": comparisons,
        "warnings": warnings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--method",
        action="append",
        nargs="+",
        metavar="LABEL_OR_FILE",
        help="LABEL RUN1.jsonl [RUN2.jsonl ...]; repeat in baseline-first order",
    )
    parser.add_argument("--baseline", action="extend", nargs="+", type=Path)
    parser.add_argument("--candidate", action="extend", nargs="+", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--out", type=Path, help="Also write JSON to a new file")
    parser.add_argument(
        "--require-parity", action="store_true", help="Exit 1 on paired differences"
    )
    args = parser.parse_args()
    methods = {}
    if args.method:
        if args.baseline or args.candidate:
            parser.error("Do not combine --method with --baseline or --candidate")
        for label, *files in args.method:
            if label in methods or not files:
                parser.error("Each --method needs a unique label and its run files")
            methods[label] = [Path(f) for f in files]
    elif args.baseline and args.candidate:
        methods = {"baseline": args.baseline, "candidate": args.candidate}
    else:
        parser.error("Use repeated --method or both --baseline and --candidate")
    try:
        result = report(methods, seed=args.seed, draws=args.draws)
        payload = json.dumps(result, indent=2, allow_nan=False)
        if args.out:
            with args.out.open("x", encoding="utf-8") as out:
                print(payload, file=out)
    except (OSError, ValueError, ArithmeticError) as exc:
        parser.error(str(exc))
    print(payload)
    if args.require_parity and any(
        c["parity"]["different"] for c in result["comparisons"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
