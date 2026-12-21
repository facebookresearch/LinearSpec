# Copyright (c) Meta Platforms, Inc. and affiliates.

"""CPU checks for multimodal drafting, including interpreted rotary kernels."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

from linear_spec.runtime import multimodal, sglang_dflash_fused as fused
from linear_spec.runtime import sglang_gdn as single, sglang_gdnb as batched


def test_batched_position_modes(monkeypatch):
    monkeypatch.setenv("LINEAR_SPEC_BATCHED", "1")
    monkeypatch.setenv("LINEAR_SPEC_BATCH_MAX", "8")
    monkeypatch.setenv("LINEAR_SPEC_MULTIMODAL", "1")
    monkeypatch.setenv("LINEAR_SPEC_MROPE", "1")
    assert batched.batch_limit(141312, "persistent") == 8
    with pytest.raises(ValueError, match="1-D"):
        fused._batch_limit()
    monkeypatch.setenv("LINEAR_SPEC_MROPE", "0")
    assert fused._batch_limit() == 8
    with pytest.raises(ValueError, match="MROPE"):
        batched.batch_limit(40960, "persistent")
    monkeypatch.setenv("LINEAR_SPEC_MULTIMODAL", "true")
    with pytest.raises(ValueError, match="MULTIMODAL"):
        fused._batch_limit()
    with pytest.raises(ValueError, match="MULTIMODAL"):
        batched.batch_limit(40960, "persistent")


def _gdn():
    """Allocate the real control ring on CPU without CUDA events or pinning."""
    pytest.importorskip("triton")
    from linear_spec.runtime import sglang_gdnb_head

    b = single.SGLangGDNDrafter.__new__(single.SGLangGDNDrafter)
    b.mrope = True
    b.max_context, b.buckets = 141312, single.BUCKETS
    b.ptr_loop = NS(vocab=248320)
    b.t32 = torch.zeros(1, dtype=torch.int32)
    b.ridx, b.midx, b.mdelta, b.anchor = [
        torch.zeros(1, dtype=torch.long) for _ in range(4)
    ]
    b.gdn_layers, b.hist = [], {}
    b.arange = torch.arange(16)
    b.pos = torch.empty_like(b.arange)
    b.out = b.pos[1:]
    b.run = lambda upper: b.gather()
    b.src_state = {30: torch.empty(16)}
    b.paged = NS(k=torch.empty(96), r2t=torch.empty(0))
    b.fast = NS(
        lm_w=torch.empty(0),
        top=[("gdn", i, None) for i in range(4)],
        verifier_w=None,
        verifier_eps=1e-6,
    )
    b.batch_max = 16
    zeros_like = torch.zeros_like
    with (
        patch.object(batched, "_check_pools"),
        patch.object(sglang_gdnb_head, "BatchedHeadLoop"),
        patch.object(torch.cuda, "Event"),
        patch.object(
            torch,
            "zeros_like",
            lambda x, **kw: zeros_like(x, **{**kw, "pin_memory": False}),
        ),
    ):
        b.batched = batched.BatchedGDNDrafter(b, b.batch_max)
    return b.batched


def test_mixed_replay_reorder_padding_and_single_reset():
    d = _gdn()
    # Observe the actual pass inputs, substituting only for the model math.
    d.kb = NS(check_inputs=Mock(), rms_norm_shift_b=lambda down, *args: (down, None))
    d._lift_rows = Mock(return_value=None)
    d._gdn = lambda *args: (None, None)
    d._attn = lambda h, x, down, pos, nb: (None, pos.view(nb, 16))
    d._lin = lambda x, w: x
    d.head.run.side_effect = lambda hidden, *args: hidden[:, 1:]
    d.graphs[10] = Mock()
    d.graphs[10].replay.side_effect = lambda: d._run(10)
    ptr = d.mdelta.data_ptr()
    t = torch.tensor([131072, 20, 1009, 4, 83, 1, 128, 5000, 4097])
    delta = torch.tensor([-100001, 0, -9, -3, 0, 0, -97, -21, -4])
    ids = torch.arange(9)
    block = torch.full((9, 16), -1, dtype=torch.long)
    for rows, shifts in (
        (ids, delta),
        (ids.flip(0), delta.flip(0)),
        (ids, torch.zeros_like(delta)),
    ):
        lengths = t[rows]
        upper = (lengths + 8).tolist()
        d.base.draft(
            lengths, rows, rows, rows + 1, upper, block[:, 1:], shifts.tolist()
        )
        rotary = lengths + shifts
        torch.testing.assert_close(block[:, 1:], rotary[:, None] + torch.arange(1, 16))
        assert (block[:, 0] == -1).all()
        assert d.mdelta.data_ptr() == ptr
        assert d.mdelta[:10].tolist() == shifts.tolist() + [int(shifts[0])]
        assert d.ctl[:3, 9].tolist() == [0, 0, 0]
        assert d.ctl[0, :9].tolist() == upper
        assert d.ctl[1:3, 0].tolist() == list(d.splits[d.base.bucket(upper[0])])
        assert d._lift_rows.call_args.args[1].tolist() == rotary.tolist() + [
            int(rotary[0])
        ]
        assert d.head.run.call_args.args[-2].tolist() == lengths.tolist() + [
            int(lengths[0])
        ]
    assert d.graphs[10].replay.call_count == 3
    for shift in (-12345, 0):
        d.base.draft(t[:1], ids[:1], ids[:1], ids[:1], [131072], block[:1, 1:], [shift])
        torch.testing.assert_close(block[0, 1:], 131072 + shift + torch.arange(1, 16))


def test_missing_malformed_or_impossible_offsets_fail_before_dispatch():
    d = _gdn()
    d.kb = NS(check_inputs=Mock())
    x = torch.tensor([8, 9])
    for n, bad in (
        (1, None),
        (2, None),
        (2, [-2]),
        (2, [0, 0, 0]),
        (2, [0, None]),
        (2, [True, 0]),
        (2, [0, 1.5]),
        (2, [-8, 0]),
        (2, [0, 2**32]),
    ):
        with pytest.raises(ValueError, match="M-RoPE"):
            d.base.draft(
                *([x[:n]] * 4),
                x[:n].tolist(),
                torch.empty(n, 15, dtype=torch.long),
                bad,
            )
    d.kb.check_inputs.assert_not_called()


def _baseline(head):
    rt = fused.DFlashFusedRuntime.__new__(fused.DFlashFusedRuntime)
    rt.device, rt.block, rt.max_b, rt.vocab = torch.device("cpu"), 16, 4, 512
    rt.head, rt.batched_mm, rt._logged_multi_request = head, True, False
    rt.graph, rt._id_ring = None, None
    pool = NS(size=3, req_to_token=torch.arange(256, dtype=torch.int32).view(4, 64))
    rt.worker = NS(model_runner=NS(req_to_token_pool=pool))
    rt.sampler = NS(out=torch.full((60,), -1, dtype=torch.long))
    rt.pools = lambda: ([], [])
    pytest.importorskip("triton")
    fd = NS(
        layers=[None],
        kv_heads=1,
        head_dim=128,
        qkv_config=(64, 128, 1, 4, 3),
        vocab=None,
    )
    rt.fast = NS(fd=fd, nsplit=32, k_blk=[torch.empty(1, 1, 16, 128)])
    rt.chain = NS(w1=torch.zeros(512, 256), w2=torch.zeros(512, 256))
    rt.build()
    rt.fast_b.trunk = Mock(return_value=(None, None))
    rt.fast_b.head = Mock(return_value=(None, torch.zeros(32, 512), torch.arange(32)))
    if head == "dspark":
        rt.chain_b.chain = Mock(return_value=torch.arange(32, 64).view(2, 16))
    return rt


def test_baseline_runtime_geometry_and_scheduler_limit():
    rt = fused.DFlashFusedRuntime.__new__(fused.DFlashFusedRuntime)
    rt.vocab, rt.max_b = 248320, 4
    vocab = NS(shape=(248320, 2560))
    layer = NS(down_w=NS(shape=(2560, 9216)))
    rt.fast = NS(
        fd=NS(
            embed=vocab,
            lm_w=vocab,
            layers=[layer] * 6,
            heads=32,
            kv_heads=8,
            head_dim=128,
        )
    )
    # At worker construction, SGLang has not sized the pool or populated
    # ModelRunner.max_running_requests. Only the server argument is available.
    args = NS(tp_size=1, attention_backend="flashinfer", max_running_requests=3)
    runner = NS(server_args=args)
    rt._check_mm_runner(runner)
    for obj, name, value in (
        (args, "max_running_requests", 5),
        (args, "tp_size", 2),
        (rt.fast.fd, "head_dim", 256),
        (layer.down_w, "shape", (2560, 9344)),
    ):
        with patch.object(obj, name, value), pytest.raises(ValueError):
            rt._check_mm_runner(runner)


@pytest.mark.parametrize("head", ["full", "dspark"])
def test_baseline_uses_physical_positions_while_target_shifts_three_axes(head):
    rt = _baseline(head)
    forward = type("ForwardBatch", (), {})
    multimodal._patch_forward_batch_info(NS(ForwardBatch=forward))
    fb = forward()
    fb.batch_size, fb.seq_lens = 2, torch.tensor([41, 20])
    fb.req_pool_indices = torch.tensor([2, 1])
    fb.input_ids = torch.arange(32)
    physical = fb.seq_lens[:, None] + torch.arange(16)
    batch = NS(multimodal_inputs=[NS(mrope_position_delta=torch.tensor([-17])), None])
    with (
        patch.object(multimodal, "_DELTAS", {}),
        patch.object(torch.Tensor, "pin_memory", lambda x: x),
    ):
        fb.compute_spec_mrope_positions(NS(device="cpu"), batch, physical)
    target = physical + torch.tensor([[-17], [0]])
    torch.testing.assert_close(fb.mrope_positions, target.flatten().expand(3, -1))
    rt.draft(fb)
    rt.fast_b.trunk.assert_called_once()
    ids, pos, _, _, table, req, lengths = rt.fast_b.trunk.call_args.args
    assert table is rt.req_to_token
    torch.testing.assert_close(ids, fb.input_ids)
    torch.testing.assert_close(pos, physical.flatten())
    torch.testing.assert_close(req, fb.req_pool_indices)
    torch.testing.assert_close(lengths, fb.seq_lens.int())
    offset = 32 if head == "dspark" else 0
    torch.testing.assert_close(
        rt.sampler.out[:30].view(2, 15), fb.input_ids.view(2, 16)[:, 1:] + offset
    )
    assert (rt.sampler.out[30:] == -1).all()
    for x, value in ((fb.input_ids, 512), (fb.req_pool_indices, -1), (fb.seq_lens, 0)):
        old = int(x[0])
        x[0] = value
        with pytest.raises(RuntimeError, match="Invalid fused draft"):
            rt.draft(fb)
        x[0] = old
    rt.fast_b.trunk.assert_called_once()


def test_placeholder_history_survives_target_mutation_and_chunking():
    rt = _baseline("dspark")

    class Worker:
        _lsf = rt
        init_cuda_graphs = Mock()
        _append_target_hidden_to_draft_kv_by_loc = Mock()

        def forward_batch_generation(self, batch):
            batch.input_ids.clamp_(0, 511)
            self._append_target_hidden_to_draft_kv_by_loc(
                target_hidden=torch.ones(1),
                positions=torch.tensor([0, 1, 2, 0, 1]),
                extend_lens=torch.tensor([3, 2]),
            )

    worker = Worker()
    with patch.dict(
        sys.modules,
        {"sglang.srt.speculative": NS(dflash_worker_v2=NS(DFlashWorkerV2=Worker))},
    ):
        fused.install()
    batch = NS(
        forward_mode=NS(is_idle=lambda: False, is_extend=lambda: True),
        req_pool_indices=torch.tensor([2, 1]),
        input_ids=torch.tensor([9, 2**32 + 6, 511, -7, 512]),
        prefix_lens=[0, 0],
        extend_lens=[3, 2],
    )
    b = single.SGLangGDNDrafter.__new__(single.SGLangGDNDrafter)
    b.ptr_loop, b.batch_max, b.r2t_w = NS(vocab=512), 4, 64
    b.tok_hist = torch.full((4, 64), 17, dtype=torch.int32)
    original = batch.input_ids.clone()
    b.write_prompt(batch)
    torch.testing.assert_close(batch.input_ids, original)
    worker.forward_batch_generation(batch)
    assert rt.id_ring[2, -3:].tolist() == b.tok_hist[2, :3].tolist() == [9, 0, 511]
    assert rt.id_ring[1, -2:].tolist() == b.tok_hist[1, :2].tolist() == [0, 0]
    assert b.tok_hist[1, 2] == -1
    rt.batch = NS(
        req_pool_indices=torch.tensor([1, 2]), input_ids=torch.tensor([4, 5, 6])
    )
    rt.append_ids(torch.tensor([2, 3, 4]), None, torch.tensor([1, 2]))
    assert rt.id_ring[2, -5:].tolist() == [9, 0, 511, 5, 6]
    assert rt.id_ring[1, -3:].tolist() == [0, 0, 4]
    rt.batch.req_pool_indices.fill_(2)
    with pytest.raises(ValueError, match="prefill"):
        rt.append_ids(torch.arange(3), None, torch.tensor([1, 2]))


def test_interpreted_multimodal_kernels():
    pytest.importorskip("triton")
    # The interpreter is selected at import time, so isolate it from the suite.
    run = subprocess.run(
        [sys.executable, str(Path(__file__).resolve())],
        env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert run.returncode == 0, run.stdout + run.stderr


def _interpret():
    import triton.language as tl
    from linear_spec.runtime import (
        fast_kernels as fk,
        sglang_gdn_kernels as sk,
        sglang_gdnb_kernels as k,
    )
    from linear_spec.runtime.fast_dflash import embed_norm_rope

    d = _gdn()
    b = d.base
    # Two live requests, one read-only copy of the first, non-monotonic pages.
    rows = d.ridx[:3]
    rows.copy_(torch.tensor([2, 0, 2]))
    t = d.t32[:3]
    t.copy_(torch.tensor([8, 12, 8]))
    d._fill_control(d.ctl, 2, 3, [12, 12], [-5, 0])
    pos = t.long() + d.mdelta[:3]
    pages = torch.arange(96, dtype=torch.int32).flip(0).view(3, 32)
    history = torch.zeros_like(pages)

    def check():
        k.check_inputs(
            t[:2],
            d.anchor[:2],
            rows[:2],
            rows[:2],
            d.ctl[0],
            pages,
            history,
            d._tail,
            d._ok,
            3,
            32,
            12,
            delta=d.mdelta,
        )

    check()
    assert d._tail.sum() == 32
    d.mdelta[0] = -8  # Valid against the loose bound, invalid against the actual T.
    with pytest.raises(RuntimeError, match="Invalid LinearSpec"):
        check()
    d.mdelta[0] = -5
    check()

    torch.manual_seed(0)
    b.inv_freq = torch.linspace(0.01, 1, 32)
    b.r2t_w, b.r2t_flat = 32, pages.flatten()
    b.lift_kv = {
        m: tuple(torch.randn(96, 1, 256).bfloat16() for _ in range(2)) for m in (27, 31)
    }
    f = d.fast
    f.kv, f.conv = [27, 31], []
    f.mx, f.sx = torch.zeros(1040), torch.ones(1040)
    enc = torch.nn.Linear(1040, 1040, bias=False)
    torch.nn.init.eye_(enc.weight)
    f.model = NS(
        embed_tokens=torch.nn.Embedding(1, 16),
        top_lift_enc=enc,
        top_lift_dec=torch.nn.Identity(),
    )
    lifted = d._lift_rows(3, pos).view(3, -1)
    for i in range(3):
        loc = pages[rows[i], t[i] - 1]
        for j, (keys, values) in enumerate(b.lift_kv.values()):
            key = single.unrope(keys[loc].float(), pos[i] - 1, b.inv_freq)
            start = 16 + j * 512
            torch.testing.assert_close(
                lifted[i, start : start + 512],
                torch.cat([key.bfloat16(), values[loc]]).flatten(),
            )

    # Only libdevice trig is unavailable to the CPU interpreter.
    with (
        patch.object(fk.libdevice, "cos", lambda x: tl.cos(x)),
        patch.object(fk.libdevice, "sin", lambda x: tl.sin(x)),
    ):
        key, val = b.lift_kv[31]
        refk, refv = key.clone(), val.clone()
        qkv = torch.randn(48, 5 * 256).bfloat16()
        w = torch.ones(256).bfloat16()
        spec = {
            "heads": 1,
            "kv_heads": 1,
            "lag_heads": 1,
            "head_dim": 256,
            "eps": 1e-6,
            "lag_eps": 1e-6,
        }
        positions = pos[:, None] + b.arange
        q, lag = k.attn_prep_b(
            qkv,
            w,
            w,
            w,
            b.inv_freq,
            positions.flatten(),
            k.PagedKV(key, val, pages, rows),
            t,
            rows,
            d.ctl[0],
            **spec,
        )
        for i, shift in enumerate((-5, 0)):
            ref = sk.PagedKV(refk, refv, pages, rows[i : i + 1])
            qi, li = sk.paged_attn_prep(
                qkv[16 * i : 16 * (i + 1)],
                w,
                w,
                w,
                b.inv_freq,
                t[i] + shift + b.arange,
                ref,
                t[i : i + 1],
                **spec,
            )
            torch.testing.assert_close(q[i], qi[0])
            torch.testing.assert_close(lag[i], li)
        torch.testing.assert_close(key, refk)
        torch.testing.assert_close(val, refv)

        # DFlash and DSpark share these kernels. Compare a whole batch with
        # separate physical 1-D blocks, including the per-request paged reads.
        from linear_spec.runtime.fast_paged_dflash import paged_block_attention
        from linear_spec.runtime.fast_paged_dflash_b import paged_block_attention_b

        emb = torch.randn(32, 256).bfloat16()
        ids = torch.arange(32)
        physical = t[:2, None] + b.arange
        inv = torch.linspace(0.01, 1, 64)
        both = embed_norm_rope(ids, emb, w, 1e-6, physical.flatten(), inv)
        qkv = torch.randn(32, 6 * 128).bfloat16()
        pools = (w[:128], w[:128], key[:, :, :128], val[:, :, :128])
        blocks = [torch.empty(2, 1, 16, 128, dtype=torch.bfloat16) for _ in range(2)]
        spec = {
            "heads": 4,
            "kv_heads": 1,
            "eps": 1e-6,
            "scale": 128**-0.5,
            "causal": True,
            "window": 10,
            "nsplit": 2,
        }
        attn = paged_block_attention_b(
            qkv, *both[2:], *pools, *blocks, pages, rows[:2], t[:2], **spec
        )
        for i in range(2):
            s = slice(16 * i, 16 * (i + 1))
            one = embed_norm_rope(ids[s], emb, w, 1e-6, t[i] + b.arange, inv)
            for part, expected in zip(both, one, strict=True):
                torch.testing.assert_close(part[s], expected)
            scratch = [torch.empty_like(x[:1]) for x in blocks]
            ref = paged_block_attention(
                qkv[s], *one[2:], *pools, *scratch, pages[rows[i]], t[i : i + 1], **spec
            )
            torch.testing.assert_close(attn[s], ref)
            for part, expected in zip(blocks, scratch, strict=True):
                torch.testing.assert_close(part[i], expected[0])


if __name__ == "__main__":
    _interpret()
