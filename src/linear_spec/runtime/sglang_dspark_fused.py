# Copyright (c) Meta Platforms, Inc. and affiliates.

"""DSpark greedy chain: top 256 base logits plus 256 recent tokens, deduplicated per slot."""

from __future__ import annotations

import os
import torch
import triton
import triton.language as tl
from safetensors import safe_open
from torch import Tensor

W1_KEY = "markov.markov_w1.weight"
W2_KEY = "markov.markov_w2.weight"

NEG = float("-inf")


@triton.jit
def _bf16(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _ord32(x):
    b = x.to(tl.int32, bitcast=True)
    return b ^ ((b >> 31) & 0x7FFFFFFF)


@triton.jit
def _vscore_kernel(
    NODE,
    W1,
    w1_stride,
    CID,
    CBASE,
    WBC,
    SC,
    inv_t,
    C: tl.constexpr,
    R: tl.constexpr,
    NC: tl.constexpr,
    CB: tl.constexpr,
    RB: tl.constexpr,
):
    """Scores of ``CB`` candidates of the node's slot:
    ``bf16(base + bf16(W2[c] . W1[token])) / T`` (``-inf`` for unused)."""
    n = tl.program_id(0)
    cb = tl.program_id(1)
    tok = tl.load(NODE + n * 2).to(tl.int64)
    slot = tl.minimum(tl.load(NODE + n * 2 + 1), C - 1)
    cc = cb * CB + tl.arange(0, CB)
    acc = tl.zeros([CB], tl.float32)
    for r0 in tl.static_range(0, R, RB):
        rr = r0 + tl.arange(0, RB)
        e = tl.load(W1 + tok * w1_stride + rr).to(tl.float32)
        w = tl.load(WBC + (slot * NC + cc[:, None]) * R + rr[None, :]).to(tl.float32)
        acc += tl.sum(w * e[None, :], axis=1)
    cid = tl.load(CID + slot * NC + cc)
    base = tl.load(CBASE + slot * NC + cc)
    score = tl.where(cid >= 0, _bf16(base + _bf16(acc)) * inv_t, float("-inf"))
    tl.store(SC + n * NC + cc, score)


@triton.jit
def _argmax_next_kernel(NODE, SC, CID, OTOK, it, C: tl.constexpr, NC: tl.constexpr):
    """The chain step after ``_vscore_kernel``: the node's best candidate
    (ties: lowest id) becomes draft ``it`` and the next input."""
    slot_raw = tl.load(NODE + 1)
    slot = tl.minimum(slot_raw, C - 1)
    cc = tl.arange(0, NC)
    score = tl.load(SC + cc)
    cid = tl.load(CID + slot * NC + cc)
    keys = tl.where(
        cid >= 0,
        (_ord32(score).to(tl.int64) << 32) | (4294967295 - cid.to(tl.int64)),
        -9223372036854775807,
    )
    best = tl.max(keys, axis=0)
    tok = 4294967295 - (best & 4294967295)
    tl.store(OTOK + it, tok)
    tl.store(NODE + 0, tok)
    tl.store(NODE + 1, slot_raw + 1)


class DSparkChain:
    def __init__(self, checkpoint: str, device: torch.device, vocab: int):
        with safe_open(
            os.path.join(checkpoint, "model.safetensors"), framework="pt"
        ) as f:
            w1, w2 = (
                f.get_tensor(k).to(device=device, dtype=torch.bfloat16)
                for k in (W1_KEY, W2_KEY)
            )
        if w1.shape != w2.shape or w1.shape != (vocab, 256):
            raise ValueError("expected vanilla Markov tables [vocab, 256]")
        slots, n_top, n_ctx, nc = 16, 256, 256, 512
        dev = device
        self.w1, self.w2 = w1.contiguous(), w2.contiguous()
        self.r = int(w1.shape[1])
        self.vocab = int(w2.shape[0])
        self.c = slots
        self.inv_t = 1.0
        self.n_top, self.n_ctx, self.nc = n_top, n_ctx, nc
        self.cid = torch.full((slots, nc), -1, device=dev, dtype=torch.int32)
        self.cbase = torch.full((slots, nc), NEG, device=dev)
        self.wbc = torch.zeros(slots, nc, self.r, device=dev, dtype=torch.bfloat16)
        self.node = torch.zeros(1, 2, device=dev, dtype=torch.int64)
        self.tokens = torch.zeros(slots, device=dev, dtype=torch.int64)
        self.sc_steps = torch.full((slots, nc), NEG, device=dev)
        self.big = 1 << 40
        self.first = torch.full((self.vocab,), self.big, device=dev, dtype=torch.int64)
        self.ar_ctx = torch.arange(n_ctx, device=dev)
        self.mark = torch.zeros(slots - 1, self.vocab, device=dev, dtype=torch.int8)
        self.ones_top = torch.ones(slots - 1, n_top, device=dev, dtype=torch.bool)

    @torch.inference_mode()
    def setup(self, base: Tensor, ctx: Tensor) -> None:
        c = self.c
        logits = base[1:]
        _, top = logits.topk(self.n_top, dim=-1, sorted=False)
        ctx = ctx.to(torch.long)
        if self.n_ctx:
            self.first.scatter_reduce_(0, ctx, self.ar_ctx, reduce="amin")
            dup_in = self.first[ctx] != self.ar_ctx
            self.first.index_fill_(0, ctx, self.big)
            self.mark.zero_()
            self.mark.scatter_(1, top, 1)
            dup = dup_in[None] | self.mark.gather(1, ctx[None].expand(c - 1, -1)).bool()
            ids = torch.cat([top, ctx[None].expand(c - 1, -1)], dim=1)
            valid = torch.cat([self.ones_top, ~dup], dim=1)
        else:
            ids, valid = top, self.ones_top
        cb = logits.gather(1, ids).float().masked_fill(~valid, NEG)
        self.cid[1:] = torch.where(valid, ids, -1).to(torch.int32)
        self.cbase[1:] = cb
        self.wbc[1:] = self.w2.index_select(0, ids.reshape(-1)).view(
            c - 1, self.nc, self.r
        )

    def _score(self, sc: Tensor) -> None:
        cb = 32
        _vscore_kernel[(1, self.nc // cb)](
            self.node,
            self.w1,
            self.w1.stride(0),
            self.cid,
            self.cbase,
            self.wbc,
            sc,
            self.inv_t,
            C=self.c,
            R=self.r,
            NC=self.nc,
            CB=cb,
            RB=min(64, self.r),
            num_warps=4,
        )

    @torch.inference_mode()
    def __call__(self, logits: Tensor, ctx: Tensor, anchor: Tensor) -> Tensor:
        self.setup(logits, ctx)
        self.node[0, 0].copy_(anchor.view(()))
        self.node[0, 1].fill_(1)
        for i in range(self.c - 1):
            sc = self.sc_steps[i + 1 : i + 2]
            self._score(sc)
            _argmax_next_kernel[(1,)](
                self.node,
                sc,
                self.cid,
                self.tokens,
                i + 1,
                C=self.c,
                NC=self.nc,
                num_warps=4,
            )
        return self.tokens[1:]
