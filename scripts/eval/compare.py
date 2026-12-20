# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Compare paired benchmark JSONL files by prompt, pooling repeated runs."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import NamedTuple


class Measurement(NamedTuple):
    decoded: int
    seconds: float
    prompt_tokens: int


def read(path: Path) -> dict[str, Measurement]:
    rows = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = row["id"]
            if key in rows:
                raise ValueError(f"Repeated id {key} in {path}")
            rows[key] = Measurement(
                row["completion_tokens"] - 1, row["decode_s"], row["prompt_tokens"]
            )
    if not rows:
        raise ValueError(f"No requests in {path}")
    return rows


def compare(baseline: list[Path], candidate: list[Path], seed: int, draws: int) -> dict:
    if len(baseline) != len(candidate) or not baseline or draws < 1:
        raise ValueError(
            "Supply one file per method per run and at least one bootstrap draw"
        )
    left, right = [read(p) for p in baseline], [read(p) for p in candidate]
    prompts = list(left[0])
    for run in left + right:
        if run.keys() != left[0].keys() or any(
            run[i].prompt_tokens != left[0][i].prompt_tokens for i in prompts
        ):
            raise ValueError("Prompt ids or input token counts do not match")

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

    # One draw selects whole prompts, retaining all runs on both sides.
    rng = random.Random(seed)
    boot = sorted(lead(rng.choices(pairs, k=len(pairs))) for _ in range(draws))
    return {
        "runs": len(left),
        "prompts": len(prompts),
        "relative_decode_speed_pct": lead(pairs),
        "paired_95pct_interval": [boot[int((draws - 1) * q)] for q in (0.025, 0.975)],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", nargs="+", type=Path, required=True)
    p.add_argument("--candidate", nargs="+", type=Path, required=True)
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    print(
        json.dumps(
            compare(args.baseline, args.candidate, args.seed, args.draws), indent=2
        )
    )


if __name__ == "__main__":
    main()
