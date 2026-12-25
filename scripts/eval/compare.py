# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Compare paired benchmark JSONL files by prompt, pooling repeated runs."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import NamedTuple, TypeVar

T = TypeVar("T")


def prompt_draws(prompts: Sequence[T], seed: int, draws: int) -> Iterator[list[T]]:
    """Sample whole prompts, retaining every method and timing run for each."""
    rng = random.Random(seed)
    for _ in range(draws):
        yield rng.choices(prompts, k=len(prompts))


def interval(values: Iterable[float]) -> list[float]:
    """Empirical 95% percentile interval using the lower order statistic."""
    ordered = sorted(values)
    return [ordered[int((len(ordered) - 1) * q)] for q in (0.025, 0.975)]


class Measurement(NamedTuple):
    decoded: int
    seconds: float
    prompt_tokens: int
    fingerprint: str | None


def read(path: Path) -> dict[str, Measurement]:
    rows = {}
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            where = f"{path}:{number}"
            if not isinstance(row, dict) or type(row.get("id")) not in (int, str):
                raise ValueError(f"{where}: expected a request id")
            key = str(row["id"])
            if not key.strip() or key in rows:
                raise ValueError(f"{where}: empty or repeated request id")
            n, seconds, prompt = (
                row.get("completion_tokens"),
                row.get("decode_s"),
                row.get("prompt_tokens"),
            )
            if type(n) is not int or n < 2 or type(prompt) is not int or prompt < 1:
                raise ValueError(
                    f"{where}: expected a prompt and at least two completion tokens"
                )
            if (
                type(seconds) not in (int, float)
                or not math.isfinite(seconds)
                or seconds <= 0
            ):
                raise ValueError(f"{where}: decode_s must be finite and positive")
            digest = row.get("request_sha256")
            if "request_sha256" in row and (
                not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest)
            ):
                raise ValueError(f"{where}: malformed request fingerprint")
            rows[key] = Measurement(n - 1, seconds, prompt, digest)
    if not rows:
        raise ValueError(f"No requests in {path}")
    return rows


def compare(baseline: list[Path], candidate: list[Path], seed: int, draws: int) -> dict:
    if len(baseline) != len(candidate) or not baseline or draws < 1:
        raise ValueError(
            "Supply one file per method per run and at least one bootstrap draw"
        )
    left, right = [read(p) for p in baseline], [read(p) for p in candidate]
    # Identical draws for the same data, even when clients shuffle request order.
    prompts = sorted(left[0])
    has_hash = left[0][prompts[0]].fingerprint is not None
    for run in left + right:
        if run.keys() != left[0].keys() or any(
            run[i].prompt_tokens != left[0][i].prompt_tokens for i in prompts
        ):
            raise ValueError("Prompt ids or input token counts do not match")
        if any(
            (run[i].fingerprint is not None) != has_hash
            or run[i].fingerprint != left[0][i].fingerprint
            for i in prompts
        ):
            raise ValueError("Mixed or mismatched request fingerprints")

    def pool(runs, key):
        return sum(run[key].decoded for run in runs), sum(
            run[key].seconds for run in runs
        )

    pairs = [(*pool(left, i), *pool(right, i)) for i in prompts]

    def lead(sample):
        a, ta, b, tb = map(sum, zip(*sample))
        if min(a, ta, b, tb) <= 0:
            raise ValueError(
                "Cannot measure a decode rate without decoded tokens and positive times"
            )
        return 100 * ((b / tb) / (a / ta) - 1)

    boot = (lead(sample) for sample in prompt_draws(pairs, seed, draws))
    return {
        "runs": len(left),
        "prompts": len(prompts),
        "relative_decode_speed_pct": lead(pairs),
        "paired_95pct_interval": interval(boot),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", nargs="+", type=Path, required=True)
    p.add_argument("--candidate", nargs="+", type=Path, required=True)
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    try:
        result = compare(args.baseline, args.candidate, args.seed, args.draws)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError, OverflowError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
