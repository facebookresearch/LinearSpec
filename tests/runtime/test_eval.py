# Copyright (c) Meta Platforms, Inc. and affiliates.

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from linear_spec.eval.benchmark import read_stream, request_body, summarize
from linear_spec.eval.evaluate import anchor_positions, block_records, read_capture
from linear_spec.eval.tau import acceptance, greedy_al
from linear_spec.runtime.prepare import rank_tokens


class CaptureTest(unittest.TestCase):
    def test_layer_order_and_rank(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.safetensors"
            hidden = torch.arange(24).float().reshape(4, 3, 2)
            save_file(
                {
                    "token_ids": torch.tensor([0, 2, 1, 2]),
                    "target_ids": torch.tensor([2, 1, 2, 3]),
                    "loss_mask": torch.tensor([0, 1, 1, 1]),
                    "aux_hidden_states": hidden,
                },
                path,
                metadata={"capture_ids": "[19,20,21]"},
            )
            batch = read_capture(path, [21, 19])
            torch.testing.assert_close(
                batch["hidden_states"], hidden[:, [2, 0]].reshape(1, 4, 4)
            )
            self.assertEqual(batch["target_ids"].tolist(), [[2, 1, 2, 3]])
            self.assertEqual(rank_tokens(path.parent, 4).tolist(), [2, 1, 0, 3])
            with self.assertRaisesRegex(ValueError, "missing layer"):
                read_capture(path, [22])

    def test_prefix_and_mask(self):
        truth = torch.tensor([[9, 1, 2, 3], [9, 1, 2, 3]])
        draft = torch.tensor([[0, 1, 3, 3], [0, 1, 2, 3]])
        valid = torch.tensor([[0, 1, 1, 1], [0, 1, 1, 0]])
        tau, hits = acceptance(draft, truth, valid)
        self.assertEqual(tau.tolist(), [2, 3])
        self.assertEqual(hits.tolist(), [[1, 0, 0], [1, 1, 0]])
        logits = torch.nn.functional.one_hot(draft, 10).float()
        records = block_records(
            (
                torch.empty(0),
                logits,
                truth,
                valid,
                torch.tensor([2, 3, 4, 5, 4, 5, 6, 7]),
            ),
            4,
            "x",
            4,
        )
        self.assertEqual([r["bucket"] for r in records], [0, 1])
        self.assertEqual(greedy_al(records)["all"]["al"], 2.5)

    def test_greedy_walk_not_anchor_average(self):
        records = [
            {"anchor": i, "sample": "x", "bucket": 0, "tau": t}
            for i, t in enumerate((2, 8, 1))
        ]
        self.assertEqual(greedy_al(records)["all"]["al"], 1.5)
        self.assertEqual(
            anchor_positions(torch.tensor([[0, 1, 1, 1, 1, 1]]), 4).tolist(), [1]
        )


class BenchmarkTest(unittest.TestCase):
    def test_request(self):
        body = request_body({"input_ids": [3, 4], "max_new": 48}, 20)
        self.assertEqual(
            body["sampling_params"], {"temperature": 0, "max_new_tokens": 20}
        )
        for bad in (
            {"text": ""},
            {"text": "hi", "input_ids": [1]},
            {"input_ids": [1], "loss_mask": [1]},
            {"text": "hi", "image_data": ["not inline"]},
        ):
            with self.assertRaises(ValueError):
                request_body(bad, 1)

    def test_stream_counts_and_timings(self):
        def event(ids, count, **kw):
            return (
                b"data: "
                + json.dumps(
                    {"output_ids": ids, "meta_info": {"completion_tokens": count, **kw}}
                ).encode()
            )

        for final in ([1, 2, 3], [2, 3]):
            chunks = [
                event([1], 1),
                event(final, 3, finish_reason={"type": "length"}, spec_verify_ct=1),
                b"data: [DONE]",
            ]
            row = read_stream(chunks, 2.0, iter([3.0, 5.0]).__next__, keep=True)
            self.assertEqual(row["output_ids"], [1, 2, 3])
            self.assertEqual(
                (row["ttft_s"], row["decode_s"], row["verify_ct"]), (1, 2, 1)
            )
            with self.assertRaisesRegex(ValueError, "Truncated"):
                read_stream(chunks[:-1], 0)
        with self.assertRaises(RuntimeError):
            read_stream([b'data: {"error":"no capacity"}'], 0)

    def test_paper_metrics(self):
        rows = [
            {"completion_tokens": 9, "verify_ct": 2, "decode_s": 1, "ttft_s": 1},
            {"completion_tokens": 5, "verify_ct": 1, "decode_s": 3, "ttft_s": 2},
        ]
        data = summarize(rows, wall_s=5)
        self.assertAlmostEqual(data["al"], 14 / 3)
        self.assertEqual(data["decode_tok_s"], 12 / 4)
        self.assertEqual(data["throughput_tok_s"], 14 / 5)
        rows[1]["verify_ct"] = 0
        with self.assertRaises(ValueError):
            summarize(rows, 5)
        self.assertIsNone(summarize(rows[1:], 5)["al"])
