# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Offline contracts for LinearSpec's initialization-only DFLASH runner."""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from linear_spec.runtime import prepare, serve


def _value(argv, flag):
    return argv[argv.index(flag) + 1]


class StubTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.target, self.draft, self.stub = (
            root / "target",
            root / "draft",
            root / "stub",
        )
        rank = root / "rank.safetensors"
        self.text = {
            "model_type": "qwen3_5_text",
            "hidden_size": 2048,
            "vocab_size": 248320,
            "num_hidden_layers": 24,
        }
        for path, config in (
            (self.target, {"text_config": self.text}),
            (
                self.draft,
                {
                    "top_layers": [20, 21, 22, 23],
                    "markov_pointer": True,
                    "transformer_layer_config": {
                        "hidden_size": 2048,
                        "vocab_size": 248320,
                    },
                },
            ),
        ):
            path.mkdir()
            (path / "config.json").write_text(json.dumps(config))
            save_file({"unused": torch.ones(1)}, path / "model.safetensors")
        save_file({"token_rank": torch.arange(65536)}, rank)
        self.cli = [
            "--method",
            "linearspec",
            "--target",
            str(self.target),
            "--draft",
            str(self.draft),
            "--token-rank",
            str(rank),
        ]

    def explicit_plan(self):
        args = serve.parser().parse_args([*self.cli, "--stub", str(self.stub)])
        return serve.server_config(args)

    def test_prepare_config_only(self):
        with patch.object(
            sys,
            "argv",
            ["prepare", "stub", "--target", str(self.target), "--out", str(self.stub)],
        ):
            prepare.main()
        self.assertEqual(list(self.stub.iterdir()), [self.stub / "config.json"])
        with self.assertRaises(FileExistsError):
            prepare.prepare_stub(self.target, self.stub)
        argv, env = self.explicit_plan()
        self.assertEqual(_value(argv, "--speculative-draft-load-format"), "dummy")
        self.assertEqual(_value(argv, "--speculative-draft-model-path"), str(self.stub))
        self.assertNotIn("--load-format", argv)
        self.assertEqual(_value(argv, "--model-path"), str(self.target))
        self.assertEqual(env["LINEAR_SPEC_GDN_CKPT"], str(self.draft))
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")
        self.assertEqual(env["TRANSFORMERS_OFFLINE"], "1")
        self.assertEqual(_value(argv, "--host"), "127.0.0.1")

    def test_dimensions(self):
        for width, depth in ((2048, 24), (2560, 32), (4096, 32)):
            cfg = prepare.stub_config(
                dict(self.text, hidden_size=width, num_hidden_layers=depth)
            )
            self.assertEqual(cfg["hidden_size"], width)
            self.assertEqual(cfg["num_target_layers"], depth)
            self.assertEqual(cfg["vocab_size"], self.text["vocab_size"])
            self.assertEqual(cfg["num_hidden_layers"], 1)
            self.assertEqual(cfg["dflash_config"]["block_size"], 16)
        for invalid in (
            {"hidden_size": 2560},
            {"num_hidden_layers": 32},
            {"vocab_size": 0},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                prepare.stub_config(self.text | invalid)

    def test_reject_modified_stub_and_sidecars(self):
        prepare.prepare_stub(self.target, self.stub)
        cfg = prepare.read_config(self.stub)
        for fields in (
            {"hidden_size": 2560},
            {"num_target_layers": 32},
            {"vocab_size": 65536},
            {"head_dim": 64},
            {"dflash_config": dict(cfg["dflash_config"], block_size=8)},
            {"dflash_config": dict(cfg["dflash_config"], mask_token_id=248320)},
        ):
            (self.stub / "config.json").write_text(json.dumps(cfg | fields))
            with (
                self.subTest(fields=fields),
                self.assertRaisesRegex(ValueError, "--stub"),
            ):
                self.explicit_plan()
        (self.stub / "config.json").write_text(json.dumps(cfg))
        (self.stub / "mask_embedding.pt").touch()
        with self.assertRaisesRegex(ValueError, "--stub"):
            self.explicit_plan()

    def test_reject_stub_as_checkpoint_even_with_weights(self):
        prepare.prepare_stub(self.target, self.stub)
        save_file({"unused": torch.ones(1)}, self.stub / "model.safetensors")
        for method in ("stock-dflash", "dflash", "dspark", "linearspec"):
            args = serve.parser().parse_args(
                [
                    "--method",
                    method,
                    "--target",
                    str(self.target),
                    "--draft",
                    str(self.stub),
                ]
            )
            with (
                self.subTest(method=method),
                self.assertRaisesRegex(ValueError, "initialization stub"),
            ):
                serve.server_config(args)
        with self.assertRaisesRegex(ValueError, "not a trained baseline"):
            prepare.dflash_config(prepare.read_config(self.stub), self.text)

    def test_unmarked_stub_requires_real_weights(self):
        self.stub.mkdir()
        cfg = dict(self.text, dflash_config={"block_size": 16}, num_target_layers=24)
        (self.stub / "config.json").write_text(json.dumps(cfg))
        with self.assertRaisesRegex(ValueError, "weights"):
            self.explicit_plan()
        save_file({"unused": torch.ones(1)}, self.stub / "model.safetensors")
        self.assertNotIn("--speculative-draft-load-format", self.explicit_plan()[0])
        sidecar = self.stub / "mask_embedding.pt"
        sidecar.touch()
        with self.assertRaisesRegex(ValueError, "mask_embedding.pt"):
            self.explicit_plan()
        sidecar.unlink()
        cfg["num_target_layers"] = 32
        (self.stub / "config.json").write_text(json.dumps(cfg))
        with self.assertRaisesRegex(ValueError, "depth"):
            self.explicit_plan()

    def test_dry_run_needs_no_device_or_temporary_directory(self):
        with (
            patch.object(sys, "argv", ["serve", *self.cli, "--dry-run"]),
            patch.object(serve, "TemporaryDirectory", side_effect=AssertionError),
            patch.object(serve, "_check_fused_device", side_effect=AssertionError),
            redirect_stdout(io.StringIO()) as output,
        ):
            serve.main()
        argv = json.loads(output.getvalue())["args"]
        self.assertEqual(_value(argv, "--speculative-draft-load-format"), "dummy")
        self.assertEqual(
            _value(argv, "--speculative-draft-model-path"), "<temporary-stub>"
        )

    def test_auto_stub_lifetime(self):
        def launch(*args, **kwargs):
            self.directory = Path(_value(sys.argv, "--speculative-draft-model-path"))
            self.assertEqual(
                prepare.read_config(self.directory), prepare.stub_config(self.text)
            )
            self.assertEqual(
                _value(sys.argv, "--speculative-draft-load-format"), "dummy"
            )
            raise RuntimeError("simulated server exit")

        with (
            patch.object(sys, "argv", ["serve", *self.cli]),
            patch.dict(os.environ),
            patch.object(serve, "_check_fused_device"),
            patch.object(serve, "version", return_value="0.5.21"),
            patch.object(serve.overlay, "install"),
            patch.object(serve.runpy, "run_module", side_effect=launch),
            self.assertRaisesRegex(RuntimeError, "simulated server exit"),
        ):
            serve.main()
        self.assertFalse(self.directory.exists())

    def test_fused_device_check(self):
        with (
            patch.object(torch.cuda, "is_available", return_value=False),
            self.assertRaisesRegex(ValueError, "A100"),
        ):
            serve._check_fused_device()
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "get_device_properties") as props,
        ):
            for major, sms in ((9, 132), (8, 14)):
                props.return_value = SimpleNamespace(
                    major=major, minor=0, multi_processor_count=sms
                )
                with self.assertRaisesRegex(ValueError, "108 SMs"):
                    serve._check_fused_device()
            props.return_value = SimpleNamespace(
                major=8, minor=0, multi_processor_count=108
            )
            serve._check_fused_device()

    def test_sglang_draft_loader(self):
        try:
            installed = version("sglang").split("+")[0]
        except PackageNotFoundError:
            installed = None
        if installed != "0.5.21":
            self.skipTest("requires the SGLang 0.5.21 serving environment")
        prepare.prepare_stub(self.target, self.stub)
        argv, env = self.explicit_plan()
        with patch.dict(os.environ, env):
            from sglang.srt.configs.load_config import LoadConfig
            from sglang.srt.configs.model_config import ModelConfig
            from sglang.srt.model_loader.loader import (
                DummyModelLoader,
                get_model_loader,
            )
            from sglang.srt.server_args import ServerArgs
            from sglang.srt.speculative.dflash_utils import parse_dflash_draft_config

            parser = argparse.ArgumentParser()
            ServerArgs.add_cli_args(parser)
            args = parser.parse_args(argv)
            self.assertEqual(args.load_format, "auto")
            config = ModelConfig(
                args.speculative_draft_model_path,
                trust_remote_code=False,
                is_draft_model=True,
                speculative_algorithm=args.speculative_algorithm,
                context_length=141312,
            )
            parsed = parse_dflash_draft_config(draft_hf_config=config.hf_config)
            self.assertEqual(parsed.resolve_block_size(default=None), 16)
            self.assertEqual(
                parsed.resolve_target_layer_ids(target_num_layers=24), [12]
            )
            loader = get_model_loader(
                LoadConfig(load_format=args.speculative_draft_load_format), config
            )
            self.assertIsInstance(loader, DummyModelLoader)
