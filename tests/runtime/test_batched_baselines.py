# Copyright (c) Meta Platforms, Inc. and affiliates.

"""CPU contracts for the fused draft worker. These tests do not launch Triton."""

from __future__ import annotations

import os
import sys
import unittest
from contextlib import nullcontext
from importlib.util import find_spec
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from linear_spec.runtime.sglang_dflash_fused import DFlashFusedRuntime, _batch_limit


class BatchLimitTest(unittest.TestCase):
    def test_opt_in(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(_batch_limit(), 1)
            os.environ["LINEAR_SPEC_BATCH_MAX"] = "8"
            for flag in ("0", "true", "01"):
                os.environ["LINEAR_SPEC_BATCHED"] = flag
                self.assertEqual(_batch_limit(), 1)
            os.environ["LINEAR_SPEC_BATCHED"] = "1"
            for cap in (2, 4, 8, 16, 32):
                os.environ["LINEAR_SPEC_BATCH_MAX"] = str(cap)
                self.assertEqual(_batch_limit(), cap)
            del os.environ["LINEAR_SPEC_BATCH_MAX"]
            for value in (None, "bad", "0", "1", "3", "64"):
                if value is not None:
                    os.environ["LINEAR_SPEC_BATCH_MAX"] = value
                with self.assertRaisesRegex(ValueError, "LINEAR_SPEC_BATCH_MAX"):
                    _batch_limit()


def batch(n=3):
    return NS(
        batch_size=n,
        input_ids=torch.arange(n * 16),
        req_pool_indices=torch.tensor([4, 1, 3, 2], dtype=torch.int32)[:n],
        seq_lens=torch.tensor([3, 4097, 128, 1])[:n],
    )


@unittest.skipUnless(find_spec("triton"), "Install the serving dependencies")
class FusedBatchTest(unittest.TestCase):
    def runtime(self, head="full", enabled=True):
        from linear_spec.runtime import fast_paged_dflash, sglang_dspark_fused

        fd = NS(
            layers=[NS(layer_id=0, causal=True, window=4095)],
            kv_heads=1,
            head_dim=128,
            qkv_config=(64, 128, 1, 4, 3),
            vocab=None,
        )
        base = NS(fd=fd, nsplit=32, k_blk=[torch.empty(1, 1, 16, 128)])
        worker = NS(
            use_compact_draft_cache=False,
            _noise_embed_scale=1.0,
            device="cpu",
            block_size=16,
            _full_embed_gpu=torch.empty(512, 1),
            model_runner=NS(
                model=NS(lm_head=NS(weight=torch.empty(512, 1))),
                model_config=NS(vocab_size=512),
                req_to_token_pool=NS(size=4, req_to_token=torch.zeros(5, 32)),
            ),
            draft_model=NS(block_size=16),
            draft_model_runner=NS(token_to_kv_pool=Mock()),
        )
        env = {
            "LINEAR_SPEC_BATCHED": str(int(enabled)),
            "LINEAR_SPEC_BATCH_MAX": "4",
            "LINEAR_SPEC_DFLASH_HEAD": head,
            "LINEAR_SPEC_DSPARK_CKPT": "synthetic",
        }
        modules = {
            "sglang.srt.speculative": NS(
                dflash_worker_v2=NS(unwrap_lora_layer=lambda m: m)
            )
        }
        tables = NS(get_tensor=lambda key: torch.arange(512)[:, None].expand(-1, 256))
        with (
            patch.dict(os.environ, env),
            patch.dict(sys.modules, modules),
            patch.object(fast_paged_dflash, "FastPagedDFlash", return_value=base),
            patch.object(
                sglang_dspark_fused, "safe_open", return_value=nullcontext(tables)
            ),
        ):
            return DFlashFusedRuntime(worker)

    def test_default_replays_one_graph_per_request(self):
        for head in ("full", "dspark"):
            with self.subTest(head=head):
                rt = self.runtime(head, enabled=False)
                rt.build()
                self.assertFalse(hasattr(rt, "fast_b"))
                rt.graph = Mock()
                rt.graph.replay.side_effect = lambda rt=rt: rt.g_out.copy_(
                    rt.g_ids[1:] + rt.g_req + rt.g_t
                )
                fb = batch()
                with self.assertLogs(
                    DFlashFusedRuntime.__module__, level="INFO"
                ) as logs:
                    rt.draft(batch(1))
                    rt.draft(batch(2))
                    rt.draft(fb)
                self.assertEqual(rt.graph.replay.call_count, 1 + 2 + 3)
                self.assertEqual(len(logs.records), 1)
                self.assertIn("serial batch-one replay for B=2", logs.output[0])
                expected = (
                    fb.input_ids.view(3, 16)[:, 1:]
                    + (fb.req_pool_indices + fb.seq_lens)[:, None]
                )
                torch.testing.assert_close(rt.sampler.out[:45].view(3, 15), expected)

    def test_opt_in_rejects_overflow_and_broadcast(self):
        rt = self.runtime()
        rt.graph = Mock()
        with self.assertRaisesRegex(ValueError, "batch size 5"):
            rt.draft(NS(batch_size=5))
        rt.graph.replay.assert_not_called()
        for field in ("req_pool_indices", "seq_lens"):
            fb = batch()
            setattr(fb, field, torch.tensor([1]))
            with self.assertRaisesRegex(ValueError, "per draft"):
                rt.draft(fb)

    def test_reject_unsupported_heads_and_projections(self):
        with self.assertRaises(NotImplementedError):
            self.runtime("other")
        rt = self.runtime()
        rt.fast.fd.vocab = torch.arange(512)
        with self.assertRaisesRegex(NotImplementedError, "vocabulary map"):
            rt.build()
        rt.fast.fd.vocab = None
        rt.fast.fd.qkv_config = (64, 128, 2, 4, 3)
        with self.assertRaisesRegex(NotImplementedError, "unsplit"):
            rt.build()

    def test_capture_and_replay_exact_size(self):
        rt = self.runtime()
        rt._capture_graph = Mock(side_effect=lambda *args: Mock())
        pool = object()
        with patch.object(torch.cuda, "graph_pool_handle", return_value=pool):
            rt.capture()
        self.assertEqual(
            [call.args for call in rt._capture_graph.call_args_list],
            [(1,), (4, pool), (3, pool), (2, pool)],
        )
        rt.graphs_b[3].replay.side_effect = lambda: rt.b_out[:3].copy_(rt.b_ids[:3, 1:])
        rt.sampler.out.fill_(-1)
        fb = batch()
        with self.assertLogs(DFlashFusedRuntime.__module__, level="INFO") as logs:
            rt.draft(fb)
            rt.draft(fb)
        self.assertEqual(
            [record.getMessage() for record in logs.records],
            ["LinearSpec fused DFlash: first batched draft B=3 cap=4 mode=cuda_graph"],
        )
        self.assertEqual(rt.graphs_b[3].replay.call_count, 2)
        rt.graphs_b[2].replay.assert_not_called()
        rt.graphs_b[4].replay.assert_not_called()
        rt.graph.replay.assert_not_called()
        torch.testing.assert_close(
            rt.sampler.out[:45].view(3, 15), fb.input_ids.view(3, 16)[:, 1:]
        )
        self.assertEqual(rt.sampler.out[45].item(), -1)
        rt.draft(batch(1))
        rt.graph.replay.assert_called_once()

    def test_eager_positions_pages_and_head_selection(self):
        for head in ("full", "dspark"):
            with self.subTest(head=head):
                rt = self.runtime(head)
                rt.build()
                fb = batch()
                ids = fb.input_ids.view(3, 16)
                logits = torch.zeros(48, 512)
                rt.fast_b.trunk = Mock(return_value=(None, None))
                rt.fast_b.head = Mock(return_value=(None, logits, fb.input_ids + 100))
                if head == "dspark":
                    rt.id_ring.copy_(torch.arange(5, dtype=torch.int32)[:, None])
                    rt.chain_b.setup = Mock()
                    rt.chain_b.chain = Mock(return_value=ids + 200)
                rt.draft(fb)
                rt.fast_b.trunk.assert_called_once()
                rt.fast_b.head.assert_called_once()
                flat, pos, _, _, pages, req, lengths = rt.fast_b.trunk.call_args.args
                self.assertIs(pages, rt.req_to_token)
                torch.testing.assert_close(flat, fb.input_ids)
                torch.testing.assert_close(req, fb.req_pool_indices.long())
                torch.testing.assert_close(lengths, fb.seq_lens.int())
                torch.testing.assert_close(
                    pos.view(3, 16), lengths[:, None] + torch.arange(16)
                )
                if head == "dspark":
                    base, ctx = rt.chain_b.setup.call_args.args
                    torch.testing.assert_close(base, logits.view(3, 16, -1))
                    torch.testing.assert_close(
                        ctx[:, :-1], req.int()[:, None].expand(3, 255)
                    )
                    torch.testing.assert_close(ctx[:, -1], ids[:, 0].int())
                    torch.testing.assert_close(
                        rt.chain_b.chain.call_args.args[0], ids[:, 0]
                    )
                offset = 200 if head == "dspark" else 100
                torch.testing.assert_close(
                    rt.sampler.out[:45].view(3, 15), ids[:, 1:] + offset
                )

    def test_dspark_candidates_match_single_after_reordering_and_commit(self):
        rt = self.runtime("dspark")
        rt.build()
        rt.batch = NS(
            req_pool_indices=torch.tensor([4, 1]),
            input_ids=torch.tensor([9, 9, 511, 8, 6, 700]),
        )
        rt.append_ids(torch.tensor([0, 1, 2, 0, 1, 2]), None, torch.tensor([3, 3]))
        rt.batch.req_pool_indices = torch.tensor([1, 4])
        rt.worker._draft_block_tokens_buf = torch.arange(32).view(2, 16)
        rt.append_ids(torch.empty(0), torch.tensor([2, 1]), None)
        self.assertEqual(rt.id_ring[1, -5:].tolist(), [8, 6, 0, 0, 1])
        self.assertEqual(rt.id_ring[4, -4:].tolist(), [9, 9, 511, 16])
        ctx = rt.id_ring[rt.batch.req_pool_indices]
        base = torch.arange(-256, 256).bfloat16().expand(16, -1)
        logits = torch.stack([base, -base])
        rt.chain_b.setup(logits, ctx)
        for row in range(2):
            rt.chain.setup(logits[row], ctx[row])
            for name in ("cid", "cbase", "wbc"):
                torch.testing.assert_close(
                    getattr(rt.chain_b, name)[row], getattr(rt.chain, name)
                )
