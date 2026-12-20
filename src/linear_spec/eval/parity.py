# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Compare greedy completions by request, independently of throughput."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def read(path: Path) -> dict[str, dict]:
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            where = f"{path}:{line_number}"
            if not isinstance(row, dict):
                raise ValueError(f"{where}: expected a result object")
            if "request_sha256" in row:
                digest = row["request_sha256"]
                if not isinstance(digest, str) or not re.fullmatch(
                    "[a-f0-9]{64}", digest
                ):
                    raise ValueError(f"{where}: malformed request fingerprint")
            key = row.get("id")
            if not isinstance(key, str) or not key or key in rows:
                raise ValueError(f"{where}: expected a unique, nonempty request id")
            ids = row.get("output_ids")
            if not isinstance(ids, list) or not ids:
                raise ValueError(f"{where}: missing output_ids; use --save-generations")
            if (
                any(type(i) is not int or i < 0 for i in ids)
                or type(row.get("completion_tokens")) is not int
                or len(ids) != row["completion_tokens"]
                or type(row.get("prompt_tokens")) is not int
                or row["prompt_tokens"] < 1
                or row.get("finish") not in ("stop", "length")
            ):
                raise ValueError(
                    f"{where}: invalid tokens, incomplete output or stop reason"
                )
            rows[key] = row
    if not rows:
        raise ValueError(f"{path}: no results")
    return rows


def compare(baseline: Path, candidate: Path, *, allow_legacy: bool = False) -> dict:
    left, right = read(baseline), read(candidate)
    if left.keys() != right.keys():
        raise ValueError("Request ids do not match")
    differences = []
    verified = True
    for key, a in left.items():
        b = right[key]
        if a["prompt_tokens"] != b["prompt_tokens"]:
            raise ValueError(f"{key}: different prompt token counts")
        fingerprint = a.get("request_sha256")
        if fingerprint != b.get("request_sha256"):
            raise ValueError(f"{key}: different requests or sampling parameters")
        if not fingerprint:
            if not allow_legacy:
                raise ValueError(
                    "Missing request fingerprint. Re-run both benchmarks or use --allow-legacy for old files."
                )
            verified = False
        x, y = a["output_ids"], b["output_ids"]
        if x == y and a["finish"] == b["finish"]:
            continue
        common = next(
            (i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y))
        )
        differences.append(
            {
                "id": key,
                "common_prefix_tokens": common,
                "first_mismatch_index": common if x != y else None,
                "baseline_token": x[common] if common < len(x) else None,
                "candidate_token": y[common] if common < len(y) else None,
                "baseline_finish": a["finish"],
                "candidate_finish": b["finish"],
            }
        )
    return {
        "requests": len(left),
        "matched": len(left) - len(differences),
        "request_fingerprints_checked": verified,
        "differences": differences,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument(
        "--allow-legacy",
        action="store_true",
        help="Accept older pairs without request fingerprints; verify the input files separately",
    )
    args = parser.parse_args()
    try:
        result = compare(args.baseline, args.candidate, allow_legacy=args.allow_legacy)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    if result["differences"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
