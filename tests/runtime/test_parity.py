# Copyright (c) Meta Platforms, Inc. and affiliates.

import json
import tempfile
import unittest
from pathlib import Path

from linear_spec.eval.benchmark import request_body, request_fingerprint
from linear_spec.eval.parity import compare


class ParityTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.left, self.right = (Path(folder.name) / name for name in ("a", "b"))
        self.row = {
            "id": "test",
            "prompt_tokens": 2,
            "completion_tokens": 3,
            "output_ids": [1, 2, 3],
            "finish": "length",
            "request_sha256": request_fingerprint(
                request_body({"input_ids": [4, 5]}, 3)
            ),
        }
        self.left.write_text(json.dumps(self.row))

    def check(self, **changes):
        self.right.write_text(json.dumps({**self.row, **changes}))
        return compare(self.left, self.right)

    def test_exact_and_divergence(self):
        self.assertEqual(self.check()["matched"], 1)
        mismatch = self.check(output_ids=[1, 8, 3])["differences"][0]
        self.assertEqual(mismatch["common_prefix_tokens"], 1)
        self.assertEqual(mismatch["first_mismatch_index"], 1)
        self.assertEqual(mismatch["candidate_token"], 8)
        ended = self.check(output_ids=[1, 2], completion_tokens=2, finish="stop")[
            "differences"
        ][0]
        self.assertIsNone(ended["candidate_token"])
        self.assertEqual(ended["baseline_token"], 3)
        self.assertIsNone(
            self.check(finish="stop")["differences"][0]["first_mismatch_index"]
        )

    def test_equal_lengths_do_not_prove_same_request(self):
        for body in (
            request_body({"input_ids": [5, 4]}, 3),
            request_body({"input_ids": [4, 5]}, 4),
        ):
            with self.assertRaisesRegex(ValueError, "different requests"):
                self.check(request_sha256=request_fingerprint(body))
        with self.assertRaisesRegex(ValueError, "invalid tokens"):
            self.check(output_ids=[1, 2])
        with self.assertRaisesRegex(ValueError, "unique"):
            self.right.write_text((json.dumps(self.row) + "\n") * 2)
            compare(self.left, self.right)

    def test_legacy_cannot_hide_a_malformed_or_one_sided_fingerprint(self):
        for value in (True, None, "", "a" * 63, "z" * 64):
            row = json.dumps({**self.row, "request_sha256": value})
            self.left.write_text(row)
            self.right.write_text(row)
            with self.assertRaisesRegex(ValueError, "malformed request fingerprint"):
                compare(self.left, self.right, allow_legacy=True)
        self.left.write_text(json.dumps(self.row))
        del self.row["request_sha256"]
        self.right.write_text(json.dumps(self.row))
        with self.assertRaisesRegex(ValueError, "different requests"):
            compare(self.left, self.right, allow_legacy=True)

    def test_legacy_is_opt_in(self):
        del self.row["request_sha256"]
        self.left.write_text(json.dumps(self.row))
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            self.check()
        self.assertFalse(
            compare(self.left, self.right, allow_legacy=True)[
                "request_fingerprints_checked"
            ]
        )
