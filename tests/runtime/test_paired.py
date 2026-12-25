# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Check the paired client using two real local streaming endpoints."""

import json
import tempfile
import threading
import unittest
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from linear_spec.eval import paired, parity


class PairedClientTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.out = Path(work.name) / "pairs"
        self.prompts = Path(work.name) / "input.jsonl"
        self.prompts.write_text(
            "".join(json.dumps({"id": i, "input_ids": [i, 4]}) + "\n" for i in range(4))
        )

    def collect(self, a=30001, b=30002):
        return paired.run(
            (paired.Endpoint("left", a), paired.Endpoint("right", b)),
            self.prompts,
            self.out,
            runs=2,
            warmup=1,
            max_new=4,
            seed=0,
        )

    def test_pairing_and_warmup(self):
        calls = {"left": [], "right": []}
        barrier = threading.Barrier(2, timeout=10)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls[self.server.label].append(body["input_ids"][0])
                # Neither request can finish before its counterpart arrives.
                barrier.wait()
                self.send_response(200)
                self.end_headers()
                for n in (1, 2):
                    meta = {
                        "completion_tokens": n,
                        "prompt_tokens": 2,
                        "spec_verify_ct": n - 1,
                    }
                    if n == 2:
                        meta["finish_reason"] = {"type": "stop"}
                    event = {"output_ids": [5, 6][:n], "meta_info": meta}
                    self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")

        with ExitStack() as stack:
            ports = []
            for label in calls:
                server = stack.enter_context(HTTPServer(("127.0.0.1", 0), Handler))
                server.label = label
                ports.append(server.server_port)
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                stack.callback(thread.join, 2)
                stack.callback(server.shutdown)
            manifest = self.collect(*ports)
        self.assertEqual(calls["left"], calls["right"])
        self.assertEqual(len(calls["left"]), 10)
        self.assertEqual(json.loads((self.out / "manifest.json").read_text()), manifest)
        for run in manifest["runs"]:
            left, right = [self.out / name for name in run["files"]]
            self.assertEqual(parity.compare(left, right)["matched"], 4)
            order = [int(k) for k in parity.read(left)]
            start = run["index"] * 5
            self.assertEqual(calls["left"][start : start + 5], [order[0], *order])
        with self.assertRaises(FileExistsError):
            self.collect(*ports)

    def test_preflight_and_failed_run(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.collect(30000, 30000)
        with patch.object(
            paired, "generate", side_effect=RuntimeError("broken stream")
        ):
            with self.assertRaisesRegex(RuntimeError, "broken stream"):
                self.collect()
        self.assertFalse(self.out.exists())
        self.prompts.write_text('{"id":1,"text":"same"}\n{"id":2,"text":"same"}\n')
        with self.assertRaisesRegex(ValueError, "duplicate rendered request"):
            self.collect()
        self.assertFalse(self.out.exists())

    def test_rejects_mismatched_lengths_and_one_token_answers(self):
        for second, message in (
            ({"prompt_tokens": 3}, "different prompt lengths"),
            ({"completion_tokens": 1}, "decode interval"),
        ):

            def fake(job, port, keep, override=second):
                result = {"prompt_tokens": 2, "completion_tokens": 2}
                if port == 30002:
                    result.update(override)
                return result

            with patch.object(paired, "generate", side_effect=fake):
                with self.assertRaisesRegex(ValueError, message):
                    self.collect()
            self.assertFalse(self.out.exists())
