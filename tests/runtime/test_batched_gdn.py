# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Batched LinearSpec worker contracts and small CPU kernel checks."""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from linear_spec.runtime import sglang_gdn as single, sglang_gdnb as batched


def _base():
    base = single.SGLangGDNDrafter.__new__(single.SGLangGDNDrafter)
    base.max_context = 40960
    base.buckets = list(single.BUCKETS[:7])
    base.t32 = torch.zeros(1, dtype=torch.int32)
    base.ridx = torch.zeros(1, dtype=torch.long)
    base.midx = torch.zeros_like(base.ridx)
    base.anchor = torch.zeros_like(base.ridx)
    base.mdelta = torch.zeros_like(base.ridx)
    base.out = torch.empty(15, dtype=torch.long)
    base.run = Mock(side_effect=lambda _: base.out.fill_(int(base.anchor)))
    return base


def _attach(base, cap):
    """Use real dispatch, bucketing and input copies, with CPU graph buffers."""
    d = batched.BatchedGDNDrafter.__new__(batched.BatchedGDNDrafter)
    base.batch_max = d.max_b = cap
    base.batched, d.base = d, base
    base.paged = NS(r2t=torch.empty(1))
    base.src_state = {30: torch.empty(cap)}
    d.kb = NS(check_inputs=Mock())
    d._ok = d._tail = None
    d.buckets = [x for x in batched.BUCKETS if x <= cap]
    d.splits = {b: (b, i + 1) for i, b in enumerate(base.buckets)}
    d.ctl = torch.full((3, cap), -1, dtype=torch.int32)
    d._pinned = [d.ctl.clone()]
    d._events = [Mock()]
    d._ring = 0
    d._logged = False
    d.graphs = {}
    d.t32 = torch.empty(cap, dtype=torch.int32)
    d.ridx = torch.empty(cap, dtype=torch.long)
    d.midx = torch.empty_like(d.ridx)
    d.anchor = torch.empty_like(d.ridx)
    d.out = torch.empty(cap, 15, dtype=torch.long)
    d._run = Mock(side_effect=lambda n: d.out[:n].copy_(d.anchor[:n, None]))
    return d


class BatchedWorkerTest(unittest.TestCase):
    def test_opt_in_limits(self):
        with patch.dict(os.environ, {}, clear=True):
            for raw in (None, "", "1", "0", "3", "33", "64", "4.0", "-8"):
                if raw is not None:
                    os.environ["LINEAR_SPEC_BATCH_MAX"] = raw
                with self.assertRaisesRegex(ValueError, "LINEAR_SPEC_BATCH_MAX"):
                    batched.batch_limit(40960, "persistent")
            for cap in (2, 4, 8, 16, 32):
                os.environ["LINEAR_SPEC_BATCH_MAX"] = str(cap)
                self.assertEqual(batched.batch_limit(141312, "persistent"), cap)
            for length, backend in (
                (16, "persistent"),
                (141313, "persistent"),
                (40960, "torch"),
            ):
                with self.assertRaises(ValueError):
                    batched.batch_limit(length, backend)
            for key in ("LINEAR_SPEC_MULTIMODAL", "LINEAR_SPEC_MROPE"):
                with (
                    patch.dict(os.environ, {key: "1"}),
                    self.assertRaisesRegex(ValueError, "text only"),
                ):
                    batched.batch_limit(40960, "persistent")

    def test_reject_invalid_runner_before_attach(self):
        base = _base()
        base.batch_max = 4
        for runner in (
            NS(max_running_requests=5),
            NS(server_args=NS(tp_size=2)),
            NS(server_args=NS(attention_backend="triton")),
        ):
            with self.assertRaises(ValueError):
                base.attach(runner)
        with self.assertRaisesRegex(RuntimeError, "Attach"):
            base.draft(None, None, None, None, [], torch.empty(2, 15))

    def test_reject_model_variants(self):
        s = NS(
            hidden_size=2560,
            intermediate_size=9216,
            num_k_heads=16,
            num_v_heads=32,
            head_k_dim=128,
            head_v_dim=128,
            conv_kernel=4,
        )
        h = NS(
            heads=16,
            kv_heads=4,
            lag_heads=4,
            head_dim=256,
            lag_topk=8,
            inv_freq=torch.ones(32),
            attn_down_w=NS(shape=(2560, 9216)),
        )
        fast = NS(
            kv=[27, 31],
            conv=[28, 29, 30],
            lm_w=NS(shape=(248320, 2560)),
            top=[("gdn", i, NS(spec=s)) for i in (28, 29, 30)] + [("attn", 31, h)],
        )
        base = NS(fast=fast, torch_head=False, markov_layer=30)
        batched._check_model(base)
        for obj, key, value in (
            (h, "kv_heads", 2),
            (h, "lag_topk", 4),
            (h, "inv_freq", torch.ones(128)),
            (s, "num_v_heads", 16),
            (fast.lm_w, "shape", (248320, 4096)),
            (base, "torch_head", True),
        ):
            with patch.object(obj, key, value), self.assertRaises(ValueError):
                batched._check_model(base)

    def test_default_and_single_request_use_original_loop(self):
        base = _base()
        ids = torch.tensor([7, 4])
        out = torch.zeros(2, 15, dtype=torch.long)
        base.draft(ids, ids, ids, ids, [7, 4], out, [-1, 0])
        self.assertEqual(base.run.call_count, 2)
        self.assertEqual(out[:, 0].tolist(), [7, 4])
        d = _attach(base, 2)
        out.zero_()
        base.draft(*([ids[:1]] * 4), [7], out[:1])
        self.assertEqual(base.run.call_count, 3)
        d._run.assert_not_called()
        self.assertEqual(out[:, 0].tolist(), [7, 0])

    def test_new_prompts_clear_reused_slots_but_chunks_keep_the_prefix(self):
        base = _base()
        base.batch_max = 4
        base.ptr_loop = NS(vocab=128)
        base.r2t_w = 64
        base.tok_hist = torch.full((3, 96), 42, dtype=torch.int32)
        batch = NS(
            input_ids=torch.tensor([11, 12, 13, 14]),
            req_pool_indices=torch.tensor([2, 0]),
            prefix_lens=[0, 1],
            extend_lens=[2, 2],
        )
        base.write_prompt(batch)
        self.assertEqual(base.tok_hist[2, :4].tolist(), [11, 12, -1, -1])
        self.assertEqual(base.tok_hist[0, :4].tolist(), [42, 13, 14, 42])
        self.assertTrue((base.tok_hist[1] == 42).all())
        batch.req_pool_indices = torch.tensor([2, 2])
        with self.assertRaises(ValueError):
            base.write_prompt(batch)
        batch.req_pool_indices = torch.tensor([2, 0])
        batch.prefix_lens = [63, 0]
        with self.assertRaises(ValueError):
            base.write_prompt(batch)

    def test_warmup_swaps_only_the_temporary_attention_view(self):
        base = _base()
        d = _attach(base, 4)
        base.paged.k = torch.empty(1)
        base.pk = NS(PagedKV=lambda k, v, r2t, idx: NS(k=k, v=v, r2t=r2t))
        base.r2t_w = 32
        original = base.r2t_flat = torch.full((32,), -1)
        attn = NS(paged=base.paged)
        d.fast = NS(top=[("attn", 31, attn)])
        with self.assertRaisesRegex(RuntimeError, "interrupt"):
            with d.warmup_single():
                self.assertIsNot(attn.paged, base.paged)
                self.assertEqual(attn.paged.r2t[0, :17].tolist(), list(range(17)))
                self.assertEqual(attn.paged.v.shape, (17, 4, 256))
                raise RuntimeError("interrupt")
        self.assertIs(attn.paged, base.paged)
        self.assertIs(base.r2t_flat, original)

    def test_all_sizes_within_cap_are_batched(self):
        base = _base()
        d = _attach(base, 32)
        for bs in range(2, 33):
            ids = torch.arange(bs)
            base.draft(
                ids + 1,
                ids,
                ids,
                ids.flip(0),
                list(range(1, bs + 1)),
                torch.empty(bs, 15, dtype=torch.int32),
            )
            d._run.assert_called_with(min(x for x in d.buckets if x >= bs))
        self.assertEqual(d._run.call_count, 31)
        base.run.assert_not_called()

    def test_mixed_buckets_padding_permutation_and_strided_output(self):
        base = _base()
        d = _attach(base, 16)
        graph = d.graphs[10] = Mock()
        graph.replay.side_effect = lambda: d.out[:10].copy_(d.anchor[:10, None])
        lengths = torch.tensor([1008, 1009, 2033, 1, 3, 7, 12, 128, 32753])
        block = torch.full((9, 16), -1, dtype=torch.long)
        block[:, 0] = torch.arange(17, 26)
        with self.assertLogs(batched.logger, level="INFO") as logs:
            for rows in (torch.arange(9), torch.arange(8, -1, -1)):
                t = lengths[rows]
                anchors = block[rows, 0].clone()
                block[:, 0] = anchors
                base.draft(t, block[:, 0], rows, rows + 2, t.tolist(), block[:, 1:])
                torch.testing.assert_close(block, anchors[:, None].expand_as(block))
                self.assertEqual(
                    d.ctl[1, :9].tolist(), [base.bucket(i) for i in t.tolist()]
                )
                self.assertEqual(d.ctl[:, 9].tolist(), [0, 0, 0])
                for stored, source in zip(
                    (d.t32, d.anchor, d.ridx, d.midx),
                    (t, anchors, rows, rows + 2),
                    strict=True,
                ):
                    self.assertEqual(
                        stored[:10].tolist(), source.tolist() + [source[0].item()]
                    )
        self.assertEqual(len(logs.output), 1)
        self.assertIn(
            "batched draft executed: batch=9 bucket=10 graph=True", logs.output[0]
        )
        self.assertEqual(graph.replay.call_count, 2)
        self.assertEqual(d._events[0].synchronize.call_count, 2)
        base.run.assert_not_called()
        d._run.assert_not_called()

    def test_no_fallback_on_bad_batch_or_execution_error(self):
        base = _base()
        d = _attach(base, 4)
        x = torch.ones(2, dtype=torch.long)
        out = torch.empty(2, 15, dtype=torch.long)
        for upper in ([1], [1, 0], [1, 40977], [2.5, 3]):
            with self.assertRaises(ValueError):
                base.draft(x, x, x, x, upper, out)
        for n in (0, 5):
            ids = torch.arange(n)
            with self.assertRaises(ValueError):
                base.draft(
                    ids, ids, ids, ids, [2] * n, torch.empty(n, 15, dtype=torch.long)
                )
        with self.assertRaises(ValueError):
            base.draft(x, x, x, x, [1, 1], out[:, :14])
        with self.assertRaises(ValueError):
            base.draft(x, x, x[:1], x, [1, 1], out)
        with self.assertRaises(ValueError):
            base.draft(x, x, x, x, [1, 1], out, [-1, 0])
        d._run.assert_not_called()
        d._run.side_effect = RuntimeError("launch failed")
        with self.assertRaisesRegex(RuntimeError, "launch failed"):
            base.draft(x, x, x, x, [1, 1], out)
        base.run.assert_not_called()
        self.assertFalse(d._logged)

    @unittest.skipUnless(
        find_spec("triton"), "Requires Triton for CPU kernel interpretation"
    )
    def test_interpreted_kernels(self):
        # Triton selects its interpreter on import. Isolate it from other
        # tests and from any subsequent CUDA launches in this process.
        run = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--interpret"],
            env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""),
            capture_output=True,
            text=True,
            timeout=90,
        )
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)


def _interpret():
    import triton.language as tl
    from linear_spec.runtime import fast_kernels as fk, sglang_gdnb_kernels as k

    table = torch.arange(96, dtype=torch.int32).reshape(3, 32)
    t = torch.tensor([8, 12], dtype=torch.int32)
    upper = t.clone()
    r = torch.tensor([1, 2])
    a = torch.zeros(2, 16, dtype=torch.long)[:, 0]
    m = r.flip(0)
    hist = torch.zeros(3, 64, dtype=torch.int32)
    flags = torch.zeros(96, dtype=torch.int32)
    ok = torch.empty(2, dtype=torch.int32)

    def check():
        k.check_inputs(t, a, r, m, upper, table, hist, flags, ok, 3, 32, 12)

    hist[1, 8:] = -1  # stale uncommitted suffix must be ignored
    check()
    torch.testing.assert_close(flags.sum(), torch.tensor(32))
    for tensor, index, value in (
        (t, 0, 0),
        (t, 0, 17),
        (upper, 0, 7),
        (a, 1, 248320),
        (r, 0, 2),
        (r, 0, -1),
        (m, 1, 2),
        (m, 0, 3),
        (table, (1, 8), -1),
        (table, (2, 27), 96),
        (table, (1, 8), int(table[2, 12])),
        (table, (1, 8), int(table[2, 3])),
        (table, (2, 3), -1),
        (hist, (1, 7), 248320),
    ):
        prev = tensor[index].item()
        tensor[index] = value
        with unittest.TestCase().assertRaisesRegex(RuntimeError, "Invalid LinearSpec"):
            check()
        tensor[index] = prev
    check()

    x = torch.arange(32).view(32, 1).expand(-1, 32).contiguous().bfloat16()
    _, res = k.rms_norm_shift_b(x, torch.zeros(32), 1e-6, x)
    idx = torch.arange(16).sub(1).clamp_min(0)
    torch.testing.assert_close(res, 2 * x[torch.cat([idx, idx + 16])])

    # Negative scores, ties, a partial final vocabulary tile and two requests.
    logits = torch.tensor(
        [[-4, -1, 7, -1, -2, 8], [1, 4, 5, 4, 0, 1]], dtype=torch.bfloat16
    )
    inside = torch.tensor([0, 0, 1, 0, 0, 1], dtype=torch.uint8)
    prefix = torch.tensor([0, 1], dtype=torch.int32)
    base = torch.empty(2, 2, dtype=torch.bfloat16)
    best = torch.empty(2, dtype=torch.int64)
    k.head_prep_sorted(logits, inside, prefix, 2, base, best, chunkv=4)
    torch.testing.assert_close(base, logits[:, [2, 5]])
    torch.testing.assert_close(0xFFFFFF - (best & 0xFFFFFF), torch.tensor([1, 1]))

    # A tiny head dimension suffices to check physical addresses. The CPU
    # interpreter doesn't implement CUDA libdevice trig; use its native trig.
    pages = torch.arange(96, dtype=torch.int32).flip(0).reshape(3, 32)
    v = torch.full((96, 1, 16), -1, dtype=torch.bfloat16)
    ids = torch.tensor([2, 0, 1])
    kv = k.PagedKV(v.clone(), v, pages, ids)
    data = torch.arange(48).reshape(48, 1).expand(48, 80).contiguous().bfloat16()
    w = torch.ones(16).bfloat16()
    with (
        patch.object(fk.libdevice, "cos", lambda x: tl.cos(x)),
        patch.object(fk.libdevice, "sin", lambda x: tl.sin(x)),
    ):
        k.attn_prep_b(
            data,
            w,
            w,
            w,
            torch.ones(2),
            torch.arange(48),
            kv,
            torch.tensor([1, 3, 9], dtype=torch.int32),
            ids,
            torch.tensor([1, 1, 0], dtype=torch.int32),
            heads=1,
            kv_heads=1,
            lag_heads=1,
            head_dim=16,
            eps=1e-6,
            lag_eps=1e-6,
        )
    expected = torch.full_like(v, -1)
    expected[pages[2, 1:17].long(), 0] = data[:16, 48:64]
    expected[pages[0, 3:19].long(), 0] = data[16:32, 48:64]
    torch.testing.assert_close(v, expected)


if __name__ == "__main__":
    if sys.argv[1:] == ["--interpret"]:
        _interpret()
    else:
        unittest.main()
