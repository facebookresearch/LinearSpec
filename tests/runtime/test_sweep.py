# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Synthetic sweep contracts; no model, server, network or GPU measurements."""

import csv
import io
import json
import signal
import sys
import tempfile
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, call, patch

from linear_spec.eval import benchmark, sweep, sweep_report
from linear_spec.runtime import serve


def _row(job, *, plain, index=0):
    key, body = job
    n = (3, 5)[index]
    decode = (1 + index) * (2 if plain else 1)
    return {
        "id": key,
        "prompt_tokens": len(body.get("input_ids", [1, 2])),
        "completion_tokens": n,
        "finish": "stop" if n == 3 else "length",
        "verify_ct": 0 if plain else (1, 3)[index],
        "output_ids": list(range(n)),
        "text": "private-completion",
        "ttft_s": 0.25,
        "decode_s": decode,
        "e2e_s": decode + 0.25,
    }


class SweepTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.prompts = self.root / "private file.jsonl"
        self.prompts.write_text(
            '{"id":"private-id","text":"private-prompt","max_new":5}\n'
            '{"id":2,"input_ids":[7,8,9],"max_new":5}\n'
        )
        self.out = self.root / "result"
        self.args = [
            "--target",
            str(self.root),
            "--workload",
            f"qa:short:{self.prompts}",
            "--output",
            str(self.out),
            "--synthetic",
        ]
        self.linear = [
            "--draft",
            str(self.root),
            "--token-rank",
            str(self.root / "rank"),
        ]
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))

    def test_parity_cannot_pass_with_no_candidate(self):
        args = sweep.parser().parse_args(
            self.args + ["--methods", "plain", "--require-parity", "--plan-only"]
        )
        with self.assertRaisesRegex(ValueError, "second method"):
            sweep.plan(args)

    def _fake_paths(self):
        (self.root / "config.json").write_text("{}")
        (self.root / "rank").touch()

    def _check_private(self):
        for path in self.out.iterdir():
            text = path.read_text()
            for value in (
                "private",
                str(self.root),
                "input_ids",
                "output_ids",
                "image_data",
            ):
                self.assertNotIn(value, text)

    def test_offline_plan_and_launcher_contract(self):
        args = (
            self.args
            + self.linear
            + [
                "--methods",
                "linearspec",
                "plain",
                "stock-dflash",
                "dspark",
                "dflash",
                "--context-lengths",
                "128",
                "256",
                "--concurrency",
                "1",
                "2",
                "--dflash-draft",
                "d flash",
                "--dspark-draft",
                "dspark",
                "--batched",
                "--memory-efficient",
                "--multimodal",
                "--workload",
                f"qa:medium:{self.prompts}",
                "--plan-only",
            ]
        )
        with (
            patch.object(sweep.subprocess, "Popen") as start,
            patch.object(sweep.socket, "socket") as socket,
        ):
            sweep.main(args)
            start.assert_not_called()
            socket.assert_not_called()
        self.assertEqual([p.name for p in self.out.iterdir()], ["manifest.json"])
        self._check_private()
        plan = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(plan["mode"], "plan-only")
        self.assertEqual(plan["cells"], 40)
        self.assertEqual(plan["workloads"][0]["known_min"], 3)
        self.assertEqual(plan["workloads"][0]["max_new_max"], 5)
        self.assertEqual(len(plan["launches"]), 20)
        self.assertEqual(plan["launches"][0]["method"], "plain")
        opts = sweep.parser().parse_args(args)
        for launch in plan["launches"]:
            argv = sweep._argv(opts, launch, 30000)
            self.assertEqual(
                argv[:3], [sys.executable, "-m", "linear_spec.runtime.serve"]
            )
            server = serve.parser().parse_args(argv[3:])
            self.assertEqual(server.max_running_requests, launch["concurrency"])
            self.assertEqual(server.context_length, launch["context_length"])
            self.assertEqual(
                server.batched,
                server.method in sweep.FUSED and launch["concurrency"] > 1,
            )
            self.assertEqual(bool(server.token_rank), server.method == "linearspec")
            self.assertEqual(server.memory_efficient, server.method == "linearspec")
            self.assertTrue(server.multimodal)
            if server.method in ("stock-dflash", "dflash"):
                self.assertEqual(server.draft.name, "d flash")
            elif server.method == "dspark":
                self.assertEqual(server.draft.name, "dspark")
            elif server.method == "plain":
                self.assertIsNone(server.draft)
        with self.assertRaises(SystemExit) as err:
            sweep.main(args)
        self.assertEqual(err.exception.code, 2)

    def test_conversations_need_rendering_before_sweep(self):
        self._fake_paths()
        self.prompts.write_text(
            '{"text":"rendered"}\n'
            '{"id":"private-id","conversations":[{"role":"user","content":"secret-prompt"}]}\n'
        )
        for flags in ([], ["--plan-only"]):
            with (
                self.subTest(flags=flags),
                redirect_stderr(io.StringIO()) as error,
                patch.object(sweep, "execute") as execute,
                self.assertRaises(SystemExit) as exc,
            ):
                sweep.main(self.args + self.linear + flags)
            self.assertEqual(exc.exception.code, 2)
            execute.assert_not_called()
            self.assertFalse(self.out.exists())
            message = error.getvalue()
            for expected in (
                "qa:short",
                "request 2",
                "conversations",
                "text",
                "input_ids",
                "eval-requests.jsonl",
                "docs/training_walkthrough.md",
            ):
                self.assertIn(expected, message)
            for unexpected in ("--tokenizer", "private-id", "secret-prompt"):
                self.assertNotIn(unexpected, message)

    def test_sweep_input_hint_only_lists_supported_forms(self):
        for row in (
            {},
            {"text": "hello", "input_ids": [1]},
            {"text": "hello", "conversations": []},
        ):
            self.prompts.write_text(json.dumps(row))
            with (
                self.subTest(row=row),
                redirect_stderr(io.StringIO()) as error,
                self.assertRaises(SystemExit),
            ):
                sweep.main(self.args + self.linear + ["--plan-only"])
            self.assertIn(
                "exactly one of rendered text or prompt-only input_ids",
                error.getvalue(),
            )
            self.assertNotIn("or conversations", error.getvalue())
            self.assertNotIn("--tokenizer", error.getvalue())
            self.assertFalse(self.out.exists())

    def test_standalone_client_can_still_render_conversations(self):
        turns = [{"role": "user", "content": "hello"}]
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.return_value = "rendered prompt"
        row = {"conversations": turns}
        self.assertEqual(
            benchmark.request_body(row, 8, tokenizer)["text"], "rendered prompt"
        )
        with self.assertRaisesRegex(ValueError, "--tokenizer"):
            benchmark.request_body(row, 8)

    def test_reject_invalid_axes_and_inputs(self):
        args = self.args + ["--plan-only", "--methods", "plain"]
        for extra in (
            ["--baseline", "dspark"],
            ["--max-new", "4"],
            ["--concurrency", "3"],
            ["--concurrency", "1", "1"],
            ["--context-lengths", "17", "17"],
            ["--workload", f"qa:short:{self.prompts}"],
            ["--workload", f"=qa:8K:{self.prompts}"],
            ["--mem-fraction-static", "nan"],
            ["--batched"],
            ["--port", "65536"],
            ["--methods", "plain", "dflash"],
            ["--methods", "plain", "dspark"],
            ["--methods", "plain", "linearspec"],
            ["--methods", "plain", "plain"],
        ):
            with self.subTest(extra=extra), self.assertRaises(SystemExit) as err:
                sweep.main(args + extra)
            self.assertEqual(err.exception.code, 2)
            self.assertFalse(self.out.exists())
        for raw in (
            "",
            "[]",
            '{"input_ids":[4,5],"max_new":16}',
            '{"text":"abc","max_new":1}',
            '{"text":"a","loss_mask":[]}',
            '{"text":"x","id":1}\n{"text":"y","id":"1"}',
            '{"text":"same"}\n{"text":"same"}',
            '{"conversations":[]}',
        ):
            self.prompts.write_text(raw)
            with self.subTest(raw=raw), self.assertRaises(SystemExit):
                sweep.main(args + ["--max-new", "16", "--context-lengths", "17"])
            self.assertFalse(self.out.exists())

    def test_synthetic_matrix_excludes_warmups_and_pairs_cells(self):
        self._fake_paths()
        launches = []
        calls = []

        @contextmanager
        def fake_server(_, launch):
            launches.append(launch)
            yield 1, 30000, "ours"

        def generate(job, *, port, keep):
            self.assertTrue(keep)
            self.assertEqual(port, 30000)
            calls.append(job[0])
            return _row(job, plain=launches[-1]["method"] == "plain", index=int(job[0]))

        times = [0, 8, 10, 22, 30, 34, 40, 46, 50, 56, 60, 68, 70, 73, 80, 84]
        with (
            patch.object(sweep, "_server", fake_server),
            patch.object(sweep, "_listener", return_value="ours"),
            patch.object(benchmark, "generate", generate),
            patch.object(sweep.time, "perf_counter", side_effect=times),
        ):
            sweep.main(
                self.args
                + self.linear
                + [
                    "--concurrency",
                    "1",
                    "2",
                    "--runs",
                    "2",
                    "--min-running-requests",
                    "4",
                ]
            )
        self.assertEqual(len(calls), 24)
        self.assertEqual(calls.count("0"), 16)
        self.assertEqual(len(launches), 4)
        self.assertTrue(all(launch["max_running_requests"] == 4 for launch in launches))
        self._check_private()
        plain, linear, concurrent, candidate = json.loads(
            (self.out / "results.json").read_text()
        )
        self.assertEqual(plain["requests"], 4)
        self.assertEqual(plain["completion_tokens"], 16)
        self.assertEqual(plain["length_finishes"], 2)
        self.assertEqual(plain["throughput_tok_s"], 16 / 20)
        self.assertIsNone(plain["al"])
        self.assertEqual(linear["al"], 16 / 8)
        self.assertIsNone(linear["al_ratio"])
        self.assertEqual(linear["decode_tok_s"], (16 - 4) / 6)
        self.assertEqual(linear["decode_speedup"], 2)
        self.assertEqual(linear["matched"], 4)
        self.assertIsNone(concurrent["decode_tok_s"])
        self.assertIsNone(candidate["decode_speedup"])
        self.assertEqual(candidate["throughput_tok_s"], 16 / 7)
        self.assertEqual(candidate["throughput_speedup"], 2)
        with (self.out / "results.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 4)
        self.assertIn("synthetic inputs", (self.out / "results.md").read_text())

    def test_finish_or_token_change_withholds_ratios(self):
        self._fake_paths()
        args = self.args + self.linear + ["--require-parity"]

        @contextmanager
        def fake_server(_, launch):
            yield launch["method"]

        def measure(_, method, jobs, warmup):
            results = [
                _row(job, plain=method == "plain", index=i)
                for i, job in enumerate(jobs)
            ]
            if method == "linearspec":
                results[0]["output_ids"][1] += 1
                results[1]["finish"] = "stop"
            return results, 8

        with (
            patch.object(sweep, "_server", fake_server),
            patch.object(sweep, "_measure", measure),
            self.assertRaises(SystemExit) as err,
        ):
            sweep.main(args)
        self.assertEqual(err.exception.code, 1)
        candidate = json.loads((self.out / "results.json").read_text())[1]
        self.assertEqual(candidate["different"], 2)
        self.assertIsNone(candidate["decode_speedup"])
        self.assertIsNone(candidate["throughput_speedup"])
        self.assertEqual(candidate["al"], 2)

    def test_invalid_measurements_and_baseline(self):
        args = sweep.parser().parse_args(self.args + self.linear)
        _, jobs = sweep._load(args.workload[0], args)
        rows = [_row(job, plain=False, index=i) for i, job in enumerate(jobs)]
        cell = {
            "method": "dflash",
            "baseline": "dflash",
            "concurrency": 1,
            "context_length": 32,
            "runs": 1,
        }
        ref = sweep_report.summarize(cell, jobs, [(rows, 4)], None)
        candidate = {**cell, "method": "linearspec"}
        data = [{**r, "verify_ct": 1} for r in rows]
        result = sweep_report.summarize(candidate, jobs, [(data, 5)], ref)
        self.assertEqual(result.summary["al_ratio"], 2)
        for bad in (
            {"id": "wrong"},
            {"verify_ct": False},
            {"verify_ct": 0},
            {"verify_ct": 3},
            {"ttft_s": float("nan")},
            {"e2e_s": 10},
            {"decode_s": -1},
            {"output_ids": [7]},
            {"prompt_tokens": 28},
            {"prompt_tokens": 3},
            {"finish": "length"},
            {"finish": "abort"},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                sweep_report.summarize(
                    candidate, jobs, [([{**rows[0], **bad}, rows[1]], 15)], ref
                )
        for runs in (
            [],
            [(rows[:1], 4)],
            [(rows, 0)],
            [(rows, 2)],
            [(rows, float("inf"))],
        ):
            with self.subTest(runs=runs), self.assertRaises(ValueError):
                sweep_report.summarize(candidate, jobs, runs, ref)
        with self.assertRaisesRegex(ValueError, "Incomparable"):
            sweep_report.summarize(
                {**candidate, "concurrency": 2}, jobs, [(rows, 5)], ref
            )
        singleton = {
            **rows[0],
            "output_ids": [1],
            "completion_tokens": 1,
            "decode_s": 0,
            "e2e_s": 0.25,
            "verify_ct": 0,
        }
        summary = sweep_report.summarize(
            cell, jobs[:1], [([singleton], 1)], None
        ).summary
        self.assertIsNone(summary["decode_tok_s"])
        self.assertIsNone(summary["al"])

    def test_changed_prompts_abort_without_partial_output(self):
        self._fake_paths()

        @contextmanager
        def change(*args):
            self.prompts.write_text('{"text":"different"}\n')
            yield None

        with (
            patch.object(sweep, "_server", change),
            patch.object(benchmark, "generate") as generate,
            self.assertRaises(SystemExit),
        ):
            sweep.main(self.args + ["--methods", "plain"])
        generate.assert_not_called()
        self.assertFalse(self.out.exists())

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux server supervision")
    def test_owned_process_cleanup_on_startup_failure_and_interrupt(self):
        self._fake_paths()
        for ready in (False, True):
            stopped = sweep.threading.Event()
            with (
                self.subTest(ready=ready),
                patch.object(sweep.socket, "socket") as sock,
                patch.object(sweep.subprocess, "Popen") as start,
                patch.object(sweep, "_health", return_value="ours") as health,
                patch.object(sweep, "_measure", side_effect=KeyboardInterrupt),
                patch.object(
                    sweep.os,
                    "killpg",
                    side_effect=lambda *_, event=stopped: event.set(),
                ) as kill,
                patch.object(
                    sweep.os,
                    "waitid",
                    side_effect=lambda *_, event=stopped: event.wait(5),
                ) as waitid,
                self.assertRaises(KeyboardInterrupt if ready else SystemExit),
            ):
                start.return_value.pid = 777
                start.return_value.stdout = io.StringIO(
                    "The server is fired up and ready to roll!\n"
                    if ready
                    else "startup failed\n"
                )
                sock.return_value.__enter__.return_value.getsockname.return_value = (
                    "127.0.0.1",
                    32123,
                )
                sweep.main(self.args + ["--methods", "plain"])
            self.assertEqual(health.call_count, int(ready))
            self.assertTrue(start.call_args.kwargs["start_new_session"])
            self.assertFalse(start.call_args.kwargs.get("shell"))
            self.assertEqual(
                kill.call_args_list,
                [call(777, signal.SIGTERM), call(777, signal.SIGKILL)],
            )
            self.assertTrue(waitid.call_args.args[2] & sweep.os.WNOWAIT)
            start.return_value.wait.assert_called_once()
            self.assertFalse(self.out.exists())

    def test_health_fails_closed_on_unrelated_listener(self):
        # Model a port that another service acquired after the bind check.
        proc = self.root / "777"
        (proc / "net").mkdir(parents=True)
        (proc / "fd").mkdir()
        (proc / "fd/5").touch()
        (proc / "net/tcp").write_text(
            "sl local_address rem_address st\n"
            "0: 0100007F:7530 00000000:0000 0A 0 0 0 0 0 123\n"
        )
        with (
            patch.object(sweep, "Path", return_value=self.root),
            patch.object(sweep, "_exited", return_value=False),
            patch.object(sweep.os, "readlink", return_value="socket:[124]") as link,
            patch.object(sweep.http.client, "HTTPConnection") as http,
        ):
            with self.assertRaisesRegex(RuntimeError, "not owned"):
                sweep._health(777, 30000, 10)
            http.assert_not_called()
            link.return_value = "socket:[123]"
            self.assertEqual(sweep._listener(777, 30000), "123")
            self.assertIsNone(sweep._listener(777, 30001))

    def test_stale_listener_never_receives_a_prompt(self):
        with (
            patch.object(sweep, "_listener", return_value="other"),
            patch.object(benchmark, "generate") as generate,
            self.assertRaisesRegex(RuntimeError, "changed"),
        ):
            sweep._measure(MagicMock(), (777, 30000, "ours"), [], 1)
        generate.assert_not_called()
        with (
            patch.object(sweep, "_listener", return_value="ours"),
            patch.object(sweep.http.client, "HTTPConnection") as http,
        ):
            conn = http.return_value
            conn.getresponse.return_value.__enter__.return_value.status = 200
            self.assertEqual(sweep._health(777, 30000, 10), "ours")
            self.assertEqual(http.call_args.args, ("127.0.0.1", 30000))
            conn.request.assert_called_once_with("GET", "/health")
            conn.close.assert_called_once()
