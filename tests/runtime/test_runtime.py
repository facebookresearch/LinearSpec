# Copyright (c) Meta Platforms, Inc. and affiliates.

from __future__ import annotations

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace as Namespace

import torch
from safetensors.torch import save_file

if find_spec("triton") is None:
    raise unittest.SkipTest("Install the GPU runtime dependencies for Triton tests")

from linear_spec.models.gdn_draft_layer import DraftGDNDecoderLayer, DraftGDNSpec
from linear_spec.runtime import fast_markov_ptr, fast_markov_smem, sglang_gdn
from linear_spec.runtime.checkpoints import _config, load_subset
from linear_spec.runtime.fast_pass import _GDN, pointer_split
from linear_spec.runtime.prepare import dflash_config
from linear_spec.runtime.serve import parser, server_config
from linear_spec.runtime.sglang_dspark_fused import DSparkChain


class ServingTest(unittest.TestCase):
    def test_paper_shapes(self):
        arms = json.loads(
            (Path(__file__).resolve().parents[2] / "configs/e3/arms.json").read_text()
        )["arms"]
        for suffix, width, depth, kv, hv in (
            ("q2", 2048, 24, 2, 16),
            ("v3", 2560, 32, 4, 32),
            ("q9", 4096, 32, 4, 32),
        ):
            name = f"tc{depth-4}_0l_ftk_lr1_lag_mkg_tconv_ptr_r3_ml256{suffix}_nh"
            raw = dict(
                arms[name]["options"], transformer_layer_config={"hidden_size": width}
            )
            target = Namespace(
                hidden_size=width,
                num_hidden_layers=depth,
                num_key_value_heads=kv,
                linear_num_value_heads=hv,
            )
            config = _config(raw, target)
            self.assertEqual(config.markov_pointer_layer, depth - 1)
            self.assertEqual(config.markov_state_layer, depth - 2)
            self.assertEqual(config.top_lift_kv, [depth - 5, depth - 1])
            self.assertEqual(config.top_lift_conv, [depth - 4, depth - 3, depth - 2])
            source = fast_markov_ptr._ptr_source(kv, hv)
            self.assertIn(f"#define HV {hv}\n", source)
            self.assertIn(f"#define PTR_KV {kv * 256}\n", source)
            self.assertIn(f"#define PROWS {fast_markov_smem.HEAD_ROWS[hv]}\n", source)
            with self.assertRaises(ValueError):
                _config({**raw, "block_size": 8}, target)

    def test_unrope_preserves_tail(self):
        x = torch.arange(24, dtype=torch.float32).view(4, 6)
        pos, inv = torch.tensor([17]), torch.tensor([0.1, 1.0])
        c, s = (pos * inv).cos(), (pos * inv).sin()
        a, b, tail = x.chunk(3, dim=-1)
        rotated = torch.cat([a * c - b * s, a * s + b * c, tail], dim=-1)
        torch.testing.assert_close(sglang_gdn.unrope(rotated, pos, inv), x)

    def test_mrope_delta_follows_request_not_index(self):
        a, b = Namespace(rid="a"), Namespace(rid="b")
        mm = Namespace(mrope_position_delta=torch.tensor([[-31]]))
        batch = Namespace(reqs=[a, b], multimodal_inputs=[mm, None])
        deltas, cache = sglang_gdn.request_deltas(batch, {})
        self.assertEqual(deltas, [-31, 0])
        batch.reqs = [b, a]
        batch.multimodal_inputs = None
        self.assertEqual(sglang_gdn.request_deltas(batch, cache)[0], [0, -31])

    def test_history_slots_and_partial_commit(self):
        d = sglang_gdn.SGLangGDNDrafter.__new__(sglang_gdn.SGLangGDNDrafter)
        d.tok_hist = torch.zeros(2, 40, dtype=torch.int32)
        d.ptr_loop = Namespace(vocab=16)
        d.ar17 = torch.arange(17)
        rows = torch.tensor([1, 0])
        d.write_prompt(
            Namespace(
                input_ids=torch.tensor([7, 8, 99, 9]),
                req_pool_indices=rows,
                prefix_lens=[0, 0],
                extend_lens=[2, 2],
            )
        )
        self.assertEqual(d.tok_hist[:, :2].tolist(), [[0, 9], [7, 8]])
        d.write_block(
            rows,
            torch.tensor([2, 2]),
            torch.tensor([5, 6]),
            torch.tensor([[1, 2, 3], [4, 5, 6]]),
        )
        # Only one draft and the bonus were committed on the first request.
        d.write_block(
            rows[:1], torch.tensor([4]), torch.tensor([2]), torch.tensor([[9, 10, 11]])
        )
        self.assertEqual(d.tok_hist[1, :8].tolist(), [7, 8, 5, 1, 2, 9, 10, 11])
        self.assertEqual(d.tok_hist[0, :6].tolist(), [0, 9, 6, 4, 5, 6])

    def test_state_and_conv_layout(self):
        d = sglang_gdn.SGLangGDNDrafter.__new__(sglang_gdn.SGLangGDNDrafter)
        d.gdn_layers = [20]
        d.t32, d.mdelta, d.mrope = torch.tensor([17]), torch.tensor([-4]), True
        d.arange = torch.arange(16)
        d.pos = torch.empty_like(d.arange)
        d.midx = torch.tensor([1])
        d.src_state = {20: torch.arange(24).reshape(2, 2, 2, 3)}
        d.src_conv = {20: torch.arange(24).reshape(2, 4, 3)}
        d.state, d.hist = {20: torch.empty(1, 2, 3, 2)}, {20: torch.empty(1, 3, 4)}
        d.gather()
        self.assertEqual(d.pos.tolist(), list(range(13, 29)))
        torch.testing.assert_close(
            d.state[20], d.src_state[20][1:].transpose(-1, -2).float()
        )
        torch.testing.assert_close(
            d.hist[20], d.src_conv[20][1:].transpose(1, 2).float()
        )
        d.buckets = [1024, 2048]
        self.assertEqual((d.bucket(1008), d.bucket(1009)), (1024, 2048))
        for b in sglang_gdn.BUCKETS:
            chunk, splits = pointer_split(b)
            self.assertGreaterEqual(chunk * splits, b + 16)

    def test_pack_projection_order(self):
        layer = DraftGDNDecoderLayer(
            DraftGDNSpec(
                hidden_size=16,
                intermediate_size=32,
                num_k_heads=1,
                num_v_heads=2,
                head_k_dim=8,
                head_v_dim=8,
            )
        )
        x = torch.randn(4, 16)
        expected = torch.cat(
            [
                getattr(layer.mixer, f"in_proj_{key}")(x)
                for key in ("qkv", "z", "b", "a")
            ],
            dim=1,
        )
        torch.testing.assert_close(x @ _GDN(layer).proj.T, expected)

    def test_dspark_deduplicates_recent_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            save_file(
                {f"markov.markov_w{i}.weight": torch.zeros(512, 256) for i in (1, 2)},
                Path(tmp) / "model.safetensors",
            )
            chain = DSparkChain(tmp, torch.device("cpu"), 512)
            ids = torch.tensor([2, 2, 511, 4] * 64)
            chain.setup(torch.arange(512).expand(16, 512).bfloat16(), ids)
            live = chain.cid[1][chain.cid[1] >= 0]
            self.assertEqual(live.numel(), 258)
            self.assertEqual(live.unique().numel(), 258)
            self.assertEqual(sorted(live[-2:].tolist()), [2, 4])

    def test_rank_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "rank.safetensors")
            save_file({"token_rank": torch.arange(65536)}, path)
            self.assertEqual(load_subset(path, 65536)[-1], 65535)
            with self.assertRaises(ValueError):
                load_subset(path, 100)

    def test_dflash_capture_offset(self):
        target = {"hidden_size": 2048, "vocab_size": 248320, "num_hidden_layers": 24}
        config = dflash_config(
            {
                "block_size": 16,
                "mask_token_id": 50,
                "aux_hidden_state_layer_ids": [2, 5, 8, 11, 13, 16, 19, 22],
                "transformer_layer_config": {
                    **target,
                    "num_hidden_layers": 6,
                    "head_dim": 128,
                },
            },
            target,
        )
        self.assertEqual(
            config["dflash_config"]["target_layer_ids"], [1, 4, 7, 10, 12, 15, 18, 21]
        )
        self.assertEqual(config["num_target_layers"], 24)

    def test_shards_and_dspark_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target, draft = root / "target", root / "draft"
            cfg = {
                "hidden_size": 2048,
                "num_hidden_layers": 24,
                "vocab_size": 512,
                "model_type": "qwen3_5_text",
            }
            for folder in (target, draft):
                folder.mkdir()
                (folder / "config.json").write_text(
                    json.dumps({**cfg, "dflash_config": {"block_size": 16}})
                )
                (folder / "model.safetensors.index.json").write_text(
                    json.dumps({"weight_map": {"weight": "part.safetensors"}})
                )
                save_file({"weight": torch.ones(1)}, folder / "part.safetensors")
            base = ["--target", str(target), "--draft", str(draft), "--method"]
            for method in ("linearspec", "dspark"):
                with self.assertRaisesRegex(ValueError, "single model.safetensors"):
                    server_config(parser().parse_args([*base, method]))
            self.assertIn(
                "DFLASH", server_config(parser().parse_args([*base, "dflash"]))[0]
            )
            args = parser().parse_args([*base, "dspark"])
            (draft / "model.safetensors.index.json").unlink()
            weights = {"markov.markov_w1.weight": torch.zeros(512, 256)}
            for width in (None, 64, 256):
                if width:
                    weights["markov.markov_w2.weight"] = torch.zeros(512, width)
                save_file(weights, draft / "model.safetensors")
                if width != 256:
                    with self.assertRaisesRegex(ValueError, "markov_w2"):
                        server_config(args)
            self.assertEqual(
                server_config(args)[1]["LINEAR_SPEC_DFLASH_HEAD"], "dspark"
            )

    def test_local_server_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {
                "hidden_size": 4096,
                "num_hidden_layers": 32,
                "vocab_size": 248320,
                "model_type": "qwen3_5_text",
            }
            for folder, data in (
                ("target", {"text_config": cfg}),
                ("baseline", {**cfg, "dflash_config": {"block_size": 16}}),
                (
                    "draft",
                    {
                        "top_layers": [28, 29, 30, 31],
                        "markov_pointer": True,
                        "transformer_layer_config": {"hidden_size": 4096},
                    },
                ),
            ):
                (root / folder).mkdir()
                (root / folder / "config.json").write_text(json.dumps(data))
                save_file(
                    {"token_rank": torch.arange(65536)},
                    root / folder / "model.safetensors",
                )
            base = ["--target", str(root / "target"), "--method"]
            for method in ("plain", "dflash", "stock-dflash", "linearspec"):
                args = [*base, method]
                if method == "linearspec":
                    args += [
                        "--draft",
                        str(root / "draft"),
                        "--token-rank",
                        str(root / "draft/model.safetensors"),
                        "--stub",
                        str(root / "baseline"),
                        "--multimodal",
                    ]
                elif method != "plain":
                    args += ["--draft", str(root / "baseline")]
                argv, env = server_config(parser().parse_args(args))
                self.assertIn("--disable-radix-cache", argv)
                self.assertIn("127.0.0.1", argv)
                self.assertEqual("DFLASH" in argv, method != "plain")
                self.assertEqual(
                    env["LINEAR_SPEC_MROPE"], "1" if method == "linearspec" else "0"
                )
            with self.assertRaises(ValueError):
                server_config(parser().parse_args([*base, "linearspec"]))
