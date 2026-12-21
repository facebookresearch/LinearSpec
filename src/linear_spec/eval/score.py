# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Score saved benchmark completions against local, request-bound references."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..data._io import json_output, json_rows, local_directory, Row
from . import parity
from .score_metrics import METRICS, answer_key, score_answer
from .workloads import _tokenizer


def _references(path: Path) -> dict[str, Row]:
    refs = {}
    fingerprints = set()
    for row in json_rows([path]):
        key = row.get("id")
        digest = row.get("request_sha256")
        if not isinstance(key, str) or not key.strip() or key in refs:
            raise ValueError("Expected unique, nonempty reference ids")
        if not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest):
            raise ValueError(f"{key}: missing or malformed reference fingerprint")
        if digest in fingerprints:
            raise ValueError(f"{key}: duplicate rendered request")
        fingerprints.add(digest)
        task = row.get("task")
        try:
            gold = answer_key(task, row)
        except ValueError as exc:
            raise ValueError(f"{key}: {exc}") from exc
        refs[key] = {"task": task, "request_sha256": digest, **gold}
    if not refs:
        raise ValueError("No references")
    return refs


def _results(path: Path, refs: dict[str, Row], paired: bool) -> dict[str, Row]:
    rows = parity.read(path)
    if rows.keys() - refs.keys():
        raise ValueError(f"{path}: result ids not in references")
    if paired and rows.keys() != refs.keys():
        raise ValueError(f"{path}: paired comparison requires all reference ids")
    for key, row in rows.items():
        if row.get("request_sha256") != refs[key]["request_sha256"]:
            raise ValueError(
                f"{key}: missing or different request fingerprint; check prompts and --max-new"
            )
    return rows


def _scores(
    keys: list[str], refs: dict[str, Row], rows: dict[str, Row], tokenizer: Any
) -> tuple[Row, list[float]]:
    missing = unparsed = capped = 0
    values = []
    for key in keys:
        if key not in rows:
            missing += 1
            values.append(0.0)
            continue
        row = rows[key]
        capped += row["finish"] == "length"
        if tokenizer is not None:
            text = tokenizer.decode(row["output_ids"], skip_special_tokens=False)
        else:
            text = row.get("text")
            if not isinstance(text, str):
                raise ValueError(
                    f"{key}: expected saved completion text or --tokenizer"
                )
        value = score_answer(refs[key], text)
        unparsed += value is None
        values.append(0.0 if value is None else value)
    return {
        "score_pct": 100 * sum(values) / len(keys),
        "parsed": len(keys) - missing - unparsed,
        "unparsed": unparsed,
        "missing": missing,
        "length_capped": capped,
    }, values


def _paired(
    candidate: list[float], baseline: list[float], draws: int, seed: int
) -> Row:
    import numpy as np

    # Resampling the vector of differences keeps both arms on the same prompts.
    delta = 100 * (np.asarray(candidate) - np.asarray(baseline))
    rng = np.random.default_rng(seed)
    means = [rng.choice(delta, size=len(delta)).mean() for _ in range(draws)]
    return {
        "delta_pp": float(delta.mean()),
        "ci95_pp": np.percentile(means, [2.5, 97.5]).tolist(),
        "wins": int((delta > 0).sum()),
        "ties": int((delta == 0).sum()),
        "losses": int((delta < 0).sum()),
        "draws": draws,
        "seed": seed,
    }


def score(
    references: Path,
    candidate: Path,
    baseline: Path | None = None,
    *,
    tokenizer: Any = None,
    draws: int = 2000,
    seed: int = 0,
) -> Row:
    """Grade one run or compare two complete runs. Never intersect ID sets."""
    if draws < 1 or seed < 0:
        raise ValueError("Expected positive --draws and nonnegative --seed")
    refs = _references(references)
    right = _results(candidate, refs, paired=baseline is not None)
    left = _results(baseline, refs, paired=True) if baseline is not None else None
    groups = defaultdict(list)
    for key in sorted(refs):
        if (
            left is not None
            and left[key]["prompt_tokens"] != right[key]["prompt_tokens"]
        ):
            raise ValueError(f"{key}: different prompt token counts")
        groups[refs[key]["task"]].append(key)

    tasks = {}
    for task, keys in groups.items():
        result = {"metric": METRICS[task], "prompts": len(keys)}
        result["candidate"], scores = _scores(keys, refs, right, tokenizer)
        if left is not None:
            result["baseline"], base = _scores(keys, refs, left, tokenizer)
            result["paired"] = _paired(scores, base, draws, seed)
        tasks[task] = result
    return {
        "source": "decoded_output_ids" if tokenizer is not None else "saved_text",
        "tasks": tasks,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--references",
        type=Path,
        required=True,
        help="Answer JSONL from eval.workloads",
    )
    parser.add_argument(
        "--candidate",
        type=Path,
        required=True,
        help="One --save-generations JSONL; absent ids score zero",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        help="Compare against this run; requires complete pairs",
    )
    parser.add_argument(
        "--tokenizer",
        type=local_directory,
        help="Decode output_ids locally, preserving thinking delimiters",
    )
    parser.add_argument(
        "--draws", type=int, default=2000, help="Paired bootstrap draws per task"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out", type=Path, help="Also write the report to a new JSON file"
    )
    args = parser.parse_args(argv)
    try:
        report = score(
            args.references,
            args.candidate,
            args.baseline,
            tokenizer=_tokenizer(args.tokenizer) if args.tokenizer else None,
            draws=args.draws,
            seed=args.seed,
        )
        payload = json.dumps(report, allow_nan=False, indent=2)
        if args.out:
            with json_output(args.out) as stream:
                stream.write(payload + "\n")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(payload)


if __name__ == "__main__":
    main()
