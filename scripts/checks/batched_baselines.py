# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Standalone synthetic CUDA regression, not an SGLang launch or benchmark.

From the checkout: PYTHONPATH=src python scripts/checks/batched_baselines.py
Use --max-batch 8 --vocab 248320 for a larger run. No checkpoint or SGLang needed.
"""

from __future__ import annotations

import argparse
import os
import sys
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from linear_spec.runtime import sglang_dspark_fused as ds
from linear_spec.runtime.sglang_dflash_fused import DFlashFusedRuntime

C, H, HKV, D, HID, INTER = 16, 32, 8, 128, 2560, 9216
LENGTH = 4352


def rnd(*shape, scale=0.02):
    return (torch.randn(*shape, device="cuda") * scale).bfloat16()


class RotaryEmbedding:
    is_neox_style, rotary_dim, base = True, D, 10000000.0


def norm(width):
    return NS(weight=1 + rnd(width, scale=0.1), variance_epsilon=1e-6)


def layer(index):
    sa = NS(
        qkv_proj=NS(weight=rnd((H + 2 * HKV) * D, HID)),
        q_norm=norm(D),
        k_norm=norm(D),
        o_proj=NS(weight=rnd(HID, H * D)),
        rotary_emb=RotaryEmbedding(),
        head_dim=D,
        num_heads=H,
        num_kv_heads=HKV,
        attn=NS(layer_id=index),
        sliding_window_size=4095 if index == 0 else -1,
        attn_type=NS(name="DECODER" if index == 0 else "ENCODER_ONLY"),
        v_scale=None,
        attention_sink_bias=None,
    )
    return NS(
        self_attn=sa,
        attention_conv=None,
        mlp_conv=None,
        input_layernorm=norm(HID),
        post_attention_layernorm=norm(HID),
        mlp=NS(
            gate_up_proj=NS(weight=rnd(2 * INTER, HID)),
            down_proj=NS(weight=rnd(HID, INTER)),
        ),
    )


def make_worker(cap, vocab):
    slots = cap + 3
    pool = (slots + 1) * LENGTH
    r2t = torch.randperm(pool, device="cuda", dtype=torch.int32).view(-1, LENGTH)
    keys = [rnd(pool, HKV, D, scale=1.0) for _ in range(2)]
    values = [rnd(pool, HKV, D, scale=1.0) for _ in range(2)]
    kv = NS(get_key_buffer=keys.__getitem__, get_value_buffer=values.__getitem__)
    runner = NS(
        model=NS(lm_head=NS(weight=rnd(vocab, HID, scale=0.05))),
        model_config=NS(vocab_size=vocab),
        max_running_requests=cap,
        req_to_token_pool=NS(req_to_token=r2t, size=slots),
    )
    return NS(
        block_size=C,
        use_compact_draft_cache=False,
        _noise_embed_scale=1.0,
        device="cuda",
        model_runner=runner,
        _full_embed_gpu=rnd(vocab, HID, scale=1.0),
        draft_model=NS(layers=[layer(0), layer(1)], norm=norm(HID), block_size=C),
        draft_model_runner=NS(token_to_kv_pool=kv),
    )


def runtime(worker, head, cap, vocab):
    # Mock only access to the SGLang module and on-disk weights.
    modules = {
        "sglang.srt.speculative": NS(dflash_worker_v2=NS(unwrap_lora_layer=lambda m: m))
    }
    env = {
        "LINEAR_SPEC_DFLASH_HEAD": head,
        "LINEAR_SPEC_DSPARK_CKPT": "synthetic",
        "LINEAR_SPEC_BATCHED": "1",
        "LINEAR_SPEC_BATCH_MAX": str(cap),
        "LINEAR_SPEC_MULTIMODAL": "0",
    }
    tables = {}
    if head == "dspark":
        tables = {k: rnd(vocab, 256, scale=0.5) for k in (ds.W1_KEY, ds.W2_KEY)}
    with (
        patch.dict(sys.modules, modules),
        patch.dict(os.environ, env),
        patch.object(
            ds, "safe_open", return_value=nullcontext(NS(get_tensor=tables.__getitem__))
        ),
    ):
        rt = DFlashFusedRuntime(worker)
    if head == "dspark":
        rt.id_ring.random_(vocab)
        rt.id_ring[:, 128:192].copy_(rt.id_ring[:, :64].clone())
    return rt


def draft(rt, ids, req, lengths):
    b = len(req)
    rt.draft(
        NS(
            batch_size=b,
            input_ids=ids.flatten(),
            req_pool_indices=req,
            seq_lens=lengths,
        )
    )
    return rt.sampler.out[: b * (C - 1)].view(b, C - 1).clone()


def check_logits(rt, ids, req, lengths):
    pos = lengths[:, None] + torch.arange(C, device="cuda")
    kp, vp = rt.pools()
    x, residual = rt.fast_b.trunk(
        ids.flatten(), pos.flatten(), kp, vp, rt.req_to_token, req, lengths
    )
    _, logits, _ = rt.fast_b.head(x, residual)
    rows = logits.view(len(req), C, -1)
    for i in range(len(req)):
        loc = rt.req_to_token.index_select(0, req[i : i + 1])[0]
        x, residual = rt.fast.trunk(ids[i], pos[i], kp, vp, loc, lengths[i : i + 1])
        _, expected, _ = rt.fast.fd.head_stage(x, residual)
        torch.testing.assert_close(rows[i], expected, atol=0, rtol=0)
    if not torch.isfinite(rows).all():
        raise AssertionError("nonfinite draft logits")


def check_batch(rt, b, vocab):
    req = torch.randperm(rt.req_to_token.size(0) - 1, device="cuda")[:b] + 1
    lengths = torch.randint(1, LENGTH - C, (b,), device="cuda", dtype=torch.int32)
    lengths[0], lengths[1] = 3, 4200
    if b > 2:
        lengths[2] = 4095
    ids = torch.full((b, C), 7, device="cuda", dtype=torch.long)
    ids[:, 0].random_(vocab)
    if rt.head == "dspark":
        ids[1, 0].copy_(rt.id_ring.index_select(0, req[1:2])[0, 5])
    got = draft(rt, ids, req, lengths)
    expected = torch.cat(
        [
            draft(rt, ids[i : i + 1], req[i : i + 1], lengths[i : i + 1])
            for i in range(b)
        ]
    )
    torch.testing.assert_close(got, expected, atol=0, rtol=0)
    if rt.graph is None and b == rt.max_b:
        check_logits(rt, ids, req, lengths)
    # Change only one request's pages, history, anchor and length, then reorder.
    changed = int(req[0])
    rt.req_to_token[changed].copy_(rt.req_to_token[changed].flip(0))
    if rt.head == "dspark":
        rt.id_ring[changed].random_(vocab)
    ids[0, 0] = (ids[0, 0] + 1) % vocab
    lengths[0] = 4097
    expected[:1].copy_(draft(rt, ids[:1], req[:1], lengths[:1]))
    reordered = draft(rt, ids.flip(0), req.flip(0), lengths.flip(0))
    torch.testing.assert_close(reordered, expected.flip(0), atol=0, rtol=0)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-batch", type=int, choices=(2, 4, 8, 16, 32), default=4)
    ap.add_argument("--vocab", type=int, default=32768)
    args = ap.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(
        including_emulation=False
    ):
        ap.error("Requires a CUDA GPU with native BF16")
    if not 512 <= args.vocab <= 248320:
        ap.error("Use a vocabulary of 512 to 248320 tokens")
    if not __debug__:
        ap.error("Run without -O: correctness assertions must be enabled")
    from linear_spec.runtime.serve import _check_fused_device

    _check_fused_device(allow_sm90=False)
    cap, vocab = args.max_batch, args.vocab
    torch.manual_seed(1)
    worker = make_worker(cap, vocab)
    sizes = list(dict.fromkeys((cap, 2, max(2, cap - 1))))
    for head in ("full", "dspark"):
        rt = runtime(worker, head, cap, vocab)
        for size in sizes:
            check_batch(rt, size, vocab)
        rt.capture()
        if rt.graph is None or set(rt.graphs_b) != set(range(2, cap + 1)):
            raise AssertionError("missing CUDA graph")
        for size in reversed(sizes):
            check_batch(rt, size, vocab)
        torch.cuda.synchronize()
        print(
            f"PASS {head}: eager logits; eager and graph drafts, isolation at B={sizes}",
            flush=True,
        )
        del rt


if __name__ == "__main__":
    main()
