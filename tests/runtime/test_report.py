# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Offline checks of the paired-run CLI with synthetic saved generations."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from linear_spec.eval.benchmark import request_body, request_fingerprint
from linear_spec.eval.parity import compare

ROOT = Path(__file__).resolve().parents[2]


def row(key, seconds=1.0, verifies=0, **changes):
    ids = {"a": [1, 2, 3], "b": [4, 5, 6, 7, 8], "c": [1, 1, 8, 7]}[key]
    return {
        "id": key,
        "request_sha256": request_fingerprint(request_body({"text": key}, 8)),
        "prompt_tokens": 2,
        "completion_tokens": len(ids),
        "verify_ct": verifies,
        "ttft_s": 1.0,
        "decode_s": seconds,
        "e2e_s": 1.0 + seconds,
        "output_ids": ids,
        "text": "private completion never exported",
        "finish": "stop",
        **changes,
    }


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def write(self, name, *records):
        path = self.root / name
        path.write_text(
            "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
        )
        return path

    def cli(self, *args, code=0, script="report.py"):
        result = subprocess.run(
            [sys.executable, ROOT / "scripts/eval" / script, *args],
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, code, result.stderr or result.stdout)
        self.assertNotIn("Traceback", result.stderr)
        self.assertNotIn("private completion", result.stdout + result.stderr)
        if code == 2:
            self.assertEqual(result.stdout, "")
            return result.stderr
        return json.loads(result.stdout)

    def test_four_methods_two_slots_share_bootstrap_draws(self):
        args = []
        for label, counts in (
            ("plain", (0, 0)),
            ("dflash", (2, 3)),
            ("dspark", (1, 3)),
            ("linearspec", (1, 2)),
        ):
            scale = 0.5 if label == "linearspec" else 1.0
            paths = [
                self.write(
                    label + "1",
                    row("a", scale, counts[0]),
                    row("b", 3 * scale, counts[1]),
                ),
                self.write(label + "2", row("b", 6, counts[1]), row("a", 2, counts[0])),
            ]
            args.extend(["--method", label, *paths])
        out = self.root / "report.json"
        data = self.cli(*args, "--out", out, "--require-parity")
        self.assertEqual(data, json.loads(out.read_text()))
        self.assertEqual(
            data["bootstrap"], {"unit": "prompt", "seed": 0, "draws": 2000}
        )
        self.assertEqual((data["runs"], data["prompts"]), (2, 2))
        self.assertEqual(len(data["comparisons"]), 6)
        self.assertIsNone(data["methods"]["plain"]["al"])
        candidate = data["methods"]["linearspec"]
        self.assertEqual(candidate["decode_tok_s"], 12 / 10)
        self.assertEqual(candidate["al"], 16 / 6)
        self.assertEqual(candidate["e2e_s"], 14)
        self.assertEqual(candidate["mean_e2e_s"], 3.5)
        self.assertEqual(candidate["mean_ttft_s"], 1)
        self.assertEqual([s["decode_tok_s"] for s in candidate["by_run"]], [3, 0.75])
        pairs = {(p["baseline"], p["candidate"]): p for p in data["comparisons"]}
        effect = pairs["plain", "linearspec"]
        self.assertAlmostEqual(effect["relative_decode_speed_pct"], 20)
        self.assertAlmostEqual(
            effect["geomean_relative_decode_speed_pct"], 100 * (math.sqrt(2) - 1)
        )
        self.assertAlmostEqual(effect["e2e_time_reduction_pct"], 12.5)
        self.assertIsNone(effect["relative_al_pct"])
        self.assertAlmostEqual(
            pairs["dflash", "linearspec"]["relative_al_pct"], 100 * (10 / 6 - 1)
        )
        # Each slot is proportional. Different prompt draws across runs or methods
        # would spuriously broaden the pooled speed interval.
        for endpoint in effect["paired_95pct_intervals"]["relative_decode_speed_pct"]:
            self.assertAlmostEqual(endpoint, 20)
        self.assertEqual(effect["parity"]["matched"], 4)
        self.assertNotIn("private completion", out.read_text())
        self.assertNotIn("output_ids", out.read_text())
        self.assertNotIn(row("a")["request_sha256"], out.read_text())
        self.cli(*args, "--draws", "5", "--out", out, code=2)
        self.assertEqual(data, json.loads(out.read_text()))

    def test_timing_only_input_checks(self):
        left = self.write("left", row("a"))
        for changes in (
            {"request_sha256": "0" * 64},
            {"request_sha256": True},
            {"decode_s": float("nan")},
            {"decode_s": -1.0},
            {"completion_tokens": 1},
        ):
            with self.subTest(changes=changes):
                right = self.write("right", {**row("a"), **changes})
                self.cli(
                    "--baseline",
                    left,
                    "--candidate",
                    right,
                    script="compare.py",
                    code=2,
                )
        timing = row("a")
        del timing["request_sha256"]
        right = self.write("right", timing)
        self.cli("--baseline", left, "--candidate", right, script="compare.py", code=2)
        left = self.write("left", timing)
        result = self.cli("--baseline", left, "--candidate", right, script="compare.py")
        self.assertEqual(result["relative_decode_speed_pct"], 0)

    def test_matches_existing_two_way_pooled_bootstrap(self):
        left = self.write("old", row("b", 4), row("a", 1), row("c", 3))
        right = self.write("new", row("c", 3), row("b", 2), row("a", 4))
        args = [
            "--baseline",
            left,
            "--candidate",
            right,
            "--seed",
            "7",
            "--draws",
            "83",
        ]
        legacy = self.cli(*args, script="compare.py")
        result = self.cli(*args)["comparisons"][0]
        self.assertEqual(
            (result["baseline"], result["candidate"]), ("baseline", "candidate")
        )
        key = "relative_decode_speed_pct"
        self.assertEqual(result[key], legacy[key])
        self.assertEqual(
            result["paired_95pct_intervals"][key], legacy["paired_95pct_interval"]
        )
        self.assertLess(legacy["paired_95pct_interval"][0], 0)
        self.assertGreater(legacy["paired_95pct_interval"][1], 0)

    def test_prefix_divergence_finish_only_and_shorter_output(self):
        old = self.write("old", row("a"), row("b"), row("c"))
        new = self.write(
            "new",
            row("a", finish="length"),
            row("b", output_ids=[4, 5, 6], completion_tokens=3, finish="length"),
            row("c", output_ids=[9, 1, 8, 7]),
        )
        args = [
            "--method",
            "original",
            old,
            "--method",
            "release",
            new,
            "--draws",
            "41",
        ]
        data = self.cli(*args)
        self.assertEqual(data, self.cli(*args, "--require-parity", code=1))
        self.assertTrue(data["warnings"])
        self.assertEqual(
            data["methods"]["release"]["finish_counts"], {"stop": 1, "length": 2}
        )
        p = data["comparisons"][0]["parity"]
        self.assertEqual(p["different"], len(compare(old, new)["differences"]))
        self.assertEqual(p["first_mismatch_index_counts"], {"0": 1, "3": 1})
        self.assertEqual(p["token_mismatches"], 2)
        self.assertEqual(p["finish_mismatches"], 2)
        self.assertEqual(p["finish_only"], 1)
        self.assertEqual(p["length_mismatches"], 1)

    def test_repeated_runs_do_not_create_independent_prompts(self):
        files = [
            self.write(str(i), row("a", finish="length" if i == 3 else "stop"))
            for i in range(4)
        ]
        data = self.cli("--baseline", *files[:2], "--candidate", *files[2:])
        self.assertEqual(data["bootstrap"]["draws"], 0)
        self.assertTrue(
            all(
                x is None
                for x in data["comparisons"][0]["paired_95pct_intervals"].values()
            )
        )
        repeat = data["methods"]["candidate"]["repeat_parity_vs_first"]
        self.assertEqual(repeat["finish_only"], 1)
        self.assertEqual(len(data["warnings"]), 3)

    def test_reject_bad_measurements_and_incomparable_requests(self):
        path = self.write("ok", row("a"))
        invalid = [
            {"decode_s": 0},
            {"decode_s": -1},
            {"ttft_s": False},
            {"ttft_s": float("nan")},
            {"e2e_s": float("inf")},
            {"e2e_s": 8},
            {"completion_tokens": 1, "output_ids": [4]},
            {"output_ids": []},
            {"verify_ct": -1},
            {"verify_ct": 3},
            {"verify_ct": True},
            {"finish": "abort"},
            {"prompt_tokens": 3},
            {"id": "different"},
            {"request_sha256": "garbage"},
            {"request_sha256": "d" * 64},
        ]
        for change in invalid:
            with self.subTest(change=change):
                bad = self.write("bad", row("a", **change))
                self.cli("--baseline", path, "--candidate", bad, code=2)
        for key in ("verify_ct", "request_sha256", "ttft_s", "e2e_s", "decode_s", "id"):
            entry = row("a")
            del entry[key]
            self.cli(
                "--baseline", path, "--candidate", self.write("bad", entry), code=2
            )
        for entries in ([], [row("a"), row("a")]):
            self.cli(
                "--baseline", path, "--candidate", self.write("bad", *entries), code=2
            )
        duplicate = self.write("duplicate", row("a"), row("a", id="alias"))
        self.assertIn(
            "repeated request fingerprint",
            self.cli("--baseline", duplicate, "--candidate", path, code=2),
        )

    def test_reject_mismatched_slots_and_method_mixups(self):
        a, b, c, d = [self.write(str(i), row("a" if i < 2 else "b")) for i in range(4)]
        spec = self.write("spec", row("a", verifies=1))
        for args in (
            [
                "--baseline",
                a,
                c,
                "--candidate",
                b,
                d,
            ],  # each pair matches, but different prompts across runs
            ["--baseline", a, b, "--candidate", c],
            ["--baseline", a, "--candidate", a],
            ["--baseline", a, "--candidate", b, "--draws", "0"],
            ["--method", "x", a, "--method", "x", b],
            ["--method", "plain", spec, "--method", "x", b],
            ["--method", "linearspec", a, "--method", "x", b],
            ["--method", "x", a, "--candidate", b],
        ):
            with self.subTest(args=args):
                self.cli(*args, code=2)
        mixed = self.write("mixed", row("a"), row("b", verifies=1))
        both = self.write("both", row("a"), row("b"))
        self.assertIn(
            "mixed plain", self.cli("--baseline", both, "--candidate", mixed, code=2)
        )
