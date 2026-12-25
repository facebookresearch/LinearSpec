# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Exercise the workload CLI without a server, network or pretrained assets."""

from __future__ import annotations

import base64
import json
import os
import re
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import patch

from linear_spec.eval import sweep, workloads
from linear_spec.eval.benchmark import request_body, request_fingerprint


class WorkloadTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        self.source = self.base / "input.jsonl"
        self.output = self.base / "prompts.jsonl"
        self.manifest = self.base / "inventory.json"
        self.enterContext(patch.dict(os.environ, HF_HUB_OFFLINE="1"))

    def write(self, *rows):
        self.source.write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )

    def build(self, family, *args):
        cli = [family, *args]
        if family != "pages":
            cli += ["--tokenizer", str(self.base)]
        if family != "retrieval":
            cli += ["--input", str(self.source)]
        cli += ["--output", str(self.output), "--manifest", str(self.manifest)]
        with redirect_stdout(StringIO()):
            workloads.main(cli)
        rows = [json.loads(s) for s in self.output.read_text().splitlines()]
        manifest = json.loads(self.manifest.read_text())
        self.assertEqual(manifest["settings"]["family"], family)
        for row, info in zip(rows, manifest["requests"], strict=True):
            self.assertEqual(row["id"], info["id"])
            body = request_body(row, limit=4096)
            self.assertEqual(request_fingerprint(body), info["request_sha256"])
            self.assertEqual(info["images"], len(row.get("image_data", [])))
            expected = len(row["input_ids"]) if "input_ids" in row else None
            self.assertEqual(info["prompt_tokens"], expected)
        return rows

    def reject(self, message, *args):
        with redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit):
            self.build(*args)
        self.assertIn(message, error.getvalue())
        self.assertFalse(self.output.exists())
        self.assertFalse(self.manifest.exists())

    def held_out(self):
        args = ["held-out", "--input", str(self.source)]
        with redirect_stdout(StringIO()) as stats:
            workloads.main([*args, "--output", str(self.output)])
        return json.loads(stats.getvalue())

    def test_held_out_keeps_first_prompt_in_order_and_sweep_stays_strict(self):
        first = {"id": "a", "input_ids": [7, 8, 90], "loss_mask": [0, 0, 1]}
        other = {"id": "b", "input_ids": [7, 9, 90], "loss_mask": [0, 0, 1]}
        repeat = {"id": "c", "input_ids": [7, 8, 91], "loss_mask": [0, 0, 1]}
        longer = {"input_ids": [7, 8, 90, 91], "loss_mask": [0, 0, 0, 1]}
        self.write(first, other, repeat, longer, first)
        original = self.source.read_bytes()
        with patch.object(workloads, "_tokenizer", side_effect=AssertionError):
            self.assertEqual(
                self.held_out(),
                {
                    "input_rows": 5,
                    "duplicates_removed": 2,
                    "unique_prompts": 3,
                },
            )
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual(
            [json.loads(s) for s in self.output.read_text().splitlines()],
            [{"input_ids": ids} for ids in ([7, 8], [7, 9], [7, 8, 90])],
        )
        args = sweep.parser().parse_args(
            [
                "--target",
                str(self.base),
                "--methods",
                "plain",
                "--workload",
                f"qa:short:{self.output}",
                "--runs",
                "2",
                "--output",
                str(self.base / "plan"),
                "--plan-only",
            ]
        )
        plan = sweep.plan(args)
        self.assertEqual(plan["runs"], 2)
        self.assertEqual(plan["workloads"][0]["requests_per_run"], 3)
        with self.output.open("a", encoding="utf-8") as out:
            out.write('{"id":"another","input_ids":[7,8]}\n')
        with self.assertRaisesRegex(ValueError, "Duplicate rendered request"):
            sweep.plan(args)

    def test_held_out_validates_even_duplicates_and_never_overwrites(self):
        valid = {"input_ids": [5, 6], "loss_mask": [0, 1]}
        for rows in (
            [],
            [valid, {"input_ids": [5, 6, 7], "loss_mask": [0, 1, 0]}],
            [valid, {"input_ids": [5, 6], "loss_mask": [0, 0]}],
            [valid, {"input_ids": [5, 6], "loss_mask": [1, 1]}],
            [valid, {"input_ids": [5, -1], "loss_mask": [0, 1]}],
            [valid, {**valid, "image_data": ["unused"]}],
        ):
            self.write(*rows)
            with (
                self.subTest(rows=rows),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                self.held_out()
            self.assertFalse(self.output.exists())
        self.write(valid)
        self.assertEqual(
            self.held_out(),
            {
                "input_rows": 1,
                "duplicates_removed": 0,
                "unique_prompts": 1,
            },
        )
        saved = self.output.read_bytes()
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self.held_out()
        self.assertEqual(self.output.read_bytes(), saved)

    def test_ambiguous_outputs_and_bad_page_paths(self):
        self.manifest = self.output
        self.reject("separate files", "pages")
        self.manifest = self.base / "manifest"
        for invalid in ([], ["https://example.invalid/page.png"], ["missing.png"]):
            self.write({"images": invalid, "question": "Which page?"})
            self.reject("image", "pages")

    @unittest.skipUnless(find_spec("PIL"), "needs Pillow")
    def test_page_order_labels_and_budget(self):
        from PIL import Image

        first, second = self.base / "z.jpg", self.base / "a.png"
        Image.new("RGB", (128, 192), "red").save(first)
        Image.new("RGB", (2048, 2048), "green").save(second)
        question = "Which page has the larger square?"
        self.write({"images": [first.name, second.name], "question": question})
        (row,) = self.build("pages")
        text = row["text"]
        self.assertEqual(row["max_new"], 1024)
        self.assertLess(text.index("verbatim"), text.index("Page 1:"))
        self.assertLess(text.index("Page 1:"), text.index("Page 2:"))
        self.assertLess(text.index("Page 2:"), text.index(question))
        self.assertEqual(
            text.count(":\n<|vision_start|><|image_pad|><|vision_end|>"), 2
        )
        a, b = [base64.b64decode(url.split(",")[1]) for url in row["image_data"]]
        self.assertEqual(a, first.read_bytes())
        with Image.open(BytesIO(b)) as image:
            self.assertEqual(image.format, "PNG")
            self.assertLessEqual(image.width * image.height, 2464 * 32**2)
            self.assertEqual(image.getpixel((0, 0)), (0, 128, 0))
        self.output.unlink()
        self.manifest.unlink()
        self.write({"images": [first.name]})
        (report,) = self.build("pages", "--task", "summary")
        self.assertEqual(report["max_new"], 2048)
        self.assertIn("550 words", report["text"])
        self.assertNotIn("quote", report["text"])

    @unittest.skipUnless(find_spec("PIL"), "needs Pillow")
    def test_no_overwrite_or_partial_publish(self):
        from PIL import Image

        Image.new("RGB", (64, 32)).save(self.base / "page.png")
        row = {"id": 1, "images": ["page.png"], "question": "Identify the shape."}
        self.write(row, row)
        self.reject("Duplicate prompt id", "pages")
        self.write(row, {**row, "id": 2, "question": "<|image_pad|>"})
        self.reject("control tokens", "pages")
        for path in (self.output, self.manifest):
            path.write_text("keep")
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.build("pages")
            self.assertEqual(path.read_text(), "keep")
            path.unlink()
            self.assertFalse(self.output.exists() or self.manifest.exists())

    def local_tokenizer(self):
        if not find_spec("transformers"):
            self.skipTest("needs Transformers")
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast

        # A reversible tokenizer with one ID per UTF-8 byte and no learned merges.
        alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
        raw = Tokenizer(models.BPE({b: i for i, b in enumerate(alphabet)}, []))
        raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        raw.decoder = decoders.ByteLevel()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=raw,
            chat_template=(
                "{% for m in messages %}{{ m.role + ': ' + m.content + '\\n' }}{% endfor %}"
                "{% if add_generation_prompt %}assistant:"
                "{{ 'thinking' if enable_thinking else 'direct' }}{% endif %}"
            ),
        )
        tokenizer.save_pretrained(self.base)
        return tokenizer

    def test_exact_retrieval_and_replay(self):
        tokenizer = self.local_tokenizer()
        rows = self.build("retrieval", "--seed", "9", "--count", "2")
        self.assertEqual(len({r["id"] for r in rows}), 6)
        self.assertEqual([len(r["input_ids"]) for r in rows], [8192, 32768, 131072] * 2)
        tags = []
        for row in rows:
            self.assertEqual(set(row), {"id", "input_ids", "max_new"})
            self.assertEqual(row["max_new"], 1024)
            text = tokenizer.decode(row["input_ids"])
            (tag,) = re.findall(r"Archive tag: ([0-9a-f]{32})", text)
            self.assertEqual(text.count(tag), 1)
            self.assertGreater(text.index("Return only") - text.index(tag), 4096)
            self.assertTrue(text.endswith("assistant:direct"))
            self.assertNotIn(tag, self.manifest.read_text())
            tags.append(tag)
        self.assertEqual(len(set(tags)), 2)
        self.output.unlink()
        self.manifest.unlink()
        other = self.build(
            "retrieval", "--seed", "9", "--count", "2", "--lengths", "8K"
        )
        self.assertEqual(rows[::3], other)
        changed = next(workloads.retrieval_rows(tokenizer, [8192], 1, seed=10))
        self.assertNotEqual(other[0]["input_ids"], changed["input_ids"])

    def test_bad_lengths_and_unfinished_chat(self):
        self.local_tokenizer()
        self.reject("distinct", "retrieval", "--lengths", "8k", "8192")
        self.reject("must exceed", "retrieval", "--lengths", "2")
        self.reject("positive", "retrieval", "--count", "0")
        self.write({"messages": [{"role": "assistant", "content": "unfinished"}]})
        self.reject("user message", "long", "--task", "chat")
        self.write({"question": "   "})
        self.reject("nonempty question", "short", "--task", "gsm8k")

    def test_multiturn_without_manifest(self):
        tokenizer = self.local_tokenizer()
        messages = [
            {"role": role, "content": f"Turn {i}"}
            for i, role in enumerate(("user", "assistant", "user"))
        ]
        self.write({"messages": messages})
        with redirect_stdout(StringIO()):
            workloads.main(
                [
                    "long",
                    "--task",
                    "chat",
                    "--tokenizer",
                    str(self.base),
                    "--input",
                    str(self.source),
                    "--output",
                    str(self.output),
                ]
            )
        row = json.loads(self.output.read_text())
        self.assertEqual(
            tokenizer.decode(row["input_ids"]),
            "user: Turn 0\nassistant: Turn 1\nuser: Turn 2\nassistant:direct",
        )
        self.assertFalse(self.manifest.exists())

    def test_local_task_adapters_and_caps(self):
        tokenizer = self.local_tokenizer()
        for family, task, field, cap, thinking in (
            ("short", "gsm8k", "question", 4096, True),
            ("short", "math", "problem", 4096, True),
            ("short", "humaneval", "prompt", 4096, True),
            ("short", "mbpp", "text", 4096, True),
            ("short", "chat", "prompt", 4096, True),
            ("long", "qa", "context", 1024, False),
            ("long", "qa-thinking", "context", 3072, True),
            ("long", "summary", "context", 1024, False),
            ("long", "code", "context", 1024, False),
            ("long", "tracking", "prompt", 512, False),
            ("long", "chat", "messages", 1024, False),
        ):
            with self.subTest(task=task):
                payload = f"Synthetic {family} {task} input."
                value = (
                    [{"role": "user", "content": payload}]
                    if field == "messages"
                    else payload
                )
                row = {field: value, "task_id": "item", "answer": "ignored-column"}
                if task.startswith("qa"):
                    row["question"] = "Which section?"
                self.write(row, row)
                (result,) = self.build(family, "--task", task, "--limit", "1")
                self.assertEqual(result["max_new"], cap)
                self.assertEqual(result["id"], f"{family}-{task}-item")
                text = tokenizer.decode(result["input_ids"])
                self.assertTrue(
                    text.endswith(
                        "assistant:thinking" if thinking else "assistant:direct"
                    )
                )
                self.assertIn(payload, text)
                self.assertNotIn("ignored-column", text)
                if task.startswith("qa"):
                    self.assertIn("verbatim", text)
                    self.assertLess(text.index(payload), text.index(row["question"]))
                self.output.unlink()
                self.manifest.unlink()
