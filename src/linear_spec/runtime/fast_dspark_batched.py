# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Batched DSpark candidate scoring and greedy chain for CUDA graph replay."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from .sglang_dspark_fused import NEG, _bf16, _ord32


@triton.jit
def _vscore_b_kernel(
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
    """``_vscore_kernel`` for request ``program_id(0)``'s node
    (``NODE [B, 5]``) over its candidates (``CID, CBASE [B, C, NC]``, ``WBC
    [B, C, NC, R]``) -> ``SC [B, NC]``."""
    n = tl.program_id(0)
    cb = tl.program_id(1)
    tok = tl.load(NODE + n * 5).to(tl.int64)
    slot = tl.minimum(tl.load(NODE + n * 5 + 1), C - 1)
    srow = n * C + slot
    cc = cb * CB + tl.arange(0, CB)
    acc = tl.zeros([CB], tl.float32)
    for r0 in tl.static_range(0, R, RB):
        rr = r0 + tl.arange(0, RB)
        e = tl.load(W1 + tok * w1_stride + rr).to(tl.float32)
        w = tl.load(WBC + (srow.to(tl.int64) * NC + cc[:, None]) * R + rr[None, :]).to(
            tl.float32
        )
        acc += tl.sum(w * e[None, :], axis=1)
    cid = tl.load(CID + srow * NC + cc)
    base = tl.load(CBASE + srow * NC + cc)
    score = tl.where(cid >= 0, _bf16(base + _bf16(acc)) * inv_t, float("-inf"))
    tl.store(SC + n * NC + cc, score)


@triton.jit
def _argmax_next_b_kernel(NODE, SC, CID, OTOK, it, C: tl.constexpr, NC: tl.constexpr):
    """``_argmax_next_kernel`` for request ``program_id(0)``: the
    best candidate (ties: lowest id) -> ``OTOK [B, C]`` column ``it`` and the
    request's next node."""
    n = tl.program_id(0)
    slot_raw = tl.load(NODE + n * 5 + 1)
    slot = tl.minimum(slot_raw, C - 1)
    cc = tl.arange(0, NC)
    score = tl.load(SC + n * NC + cc)
    cid = tl.load(CID + (n * C + slot) * NC + cc)
    keys = tl.where(
        cid >= 0,
        (_ord32(score).to(tl.int64) << 32) | (4294967295 - cid.to(tl.int64)),
        -9223372036854775807,
    )
    best = tl.max(keys, axis=0)
    tok = 4294967295 - (best & 4294967295)
    tl.store(OTOK + n * C + it, tok)
    tl.store(NODE + n * 5, tok)
    tl.store(NODE + n * 5 + 1, slot_raw + 1)


class VanillaChainB:
    """The candidate chain of DSpark's vanilla head for up to ``max_b``
    requests. ``w1, w2 [V, R]`` bf16; ``slots`` = block size C."""

    def __init__(
        self,
        w1: Tensor,
        w2: Tensor,
        slots: int,
        max_b: int,
        n_top: int = 256,
        n_ctx: int = 256,
        device: torch.device | str = "cuda",
    ) -> None:
        nc = n_top + n_ctx
        assert nc & (nc - 1) == 0 and n_ctx > 0
        dev = torch.device(device)
        self.w1, self.w2 = w1.contiguous(), w2.contiguous()
        self.r = int(w1.shape[1])
        self.c, self.n_top, self.n_ctx, self.nc = slots, n_top, n_ctx, nc
        self.max_b = max_b
        self.cid = torch.full((max_b, slots, nc), -1, device=dev, dtype=torch.int32)
        self.cbase = torch.full((max_b, slots, nc), NEG, device=dev)
        self.wbc = torch.zeros(
            max_b, slots, nc, self.r, device=dev, dtype=torch.bfloat16
        )
        self.node = torch.zeros(max_b, 5, device=dev, dtype=torch.int64)
        self.sc = torch.zeros(max_b, nc, device=dev)
        self.tokens = torch.zeros(max_b, slots, device=dev, dtype=torch.int64)
        self.root_row = torch.tensor([1, 0, 1, 0], device=dev, dtype=torch.int64)
        # strict lower triangle: context id i repeats an earlier context id j < i
        self.earlier = torch.ones(n_ctx, n_ctx, device=dev, dtype=torch.bool).tril(-1)
        self.ones_top = torch.ones(slots - 1, n_top, device=dev, dtype=torch.bool)

    @torch.inference_mode()
    def setup(self, base: Tensor, ctx: Tensor) -> None:
        """``base [B, C, V]`` bf16 slot logits, ``ctx [B, n_ctx]`` int context
        ids. Deduplicate only within the same request and slot."""
        bsz, c = base.shape[0], self.c
        logits = base[:, 1:]
        _, top = logits.topk(self.n_top, dim=-1, sorted=False)  # [B, C-1, n_top]
        ctx = ctx.to(torch.long)
        dup_in = ((ctx[:, :, None] == ctx[:, None, :]) & self.earlier).any(-1)
        in_top = (top[:, :, :, None] == ctx[:, None, None, :]).any(-2)
        dup = dup_in[:, None, :] | in_top  # [B, C-1, n_ctx]
        ctx_e = ctx[:, None, :].expand(bsz, c - 1, self.n_ctx)
        ids = torch.cat([top, ctx_e], dim=-1)
        valid = torch.cat([self.ones_top.expand(bsz, -1, -1), ~dup], dim=-1)
        cb = logits.gather(-1, ids).float().masked_fill(~valid, NEG)
        self.cid[:bsz, 1:] = torch.where(valid, ids, -1).to(torch.int32)
        self.cbase[:bsz, 1:] = cb
        self.wbc[:bsz, 1:] = self.w2.index_select(0, ids.reshape(-1)).view(
            bsz, c - 1, self.nc, self.r
        )

    @torch.inference_mode()
    def chain(self, anchor: Tensor) -> Tensor:
        """After ``setup``: ``anchor [B]`` -> the chain's tokens ``[B, C]``
        (column 0 the anchor; columns 1 .. C-1 the drafts)."""
        bsz = anchor.shape[0]
        node = self.node[:bsz]
        node[:, 0].copy_(anchor)
        node[:, 1:].copy_(self.root_row.expand(bsz, -1))
        tokens = self.tokens[:bsz]
        tokens[:, 0].copy_(anchor)
        cb = 32
        for i in range(self.c - 1):
            _vscore_b_kernel[(bsz, self.nc // cb)](
                node,
                self.w1,
                self.w1.stride(0),
                self.cid,
                self.cbase,
                self.wbc,
                self.sc,
                1.0,
                C=self.c,
                R=self.r,
                NC=self.nc,
                CB=cb,
                RB=min(64, self.r),
                num_warps=4,
            )
            _argmax_next_b_kernel[(bsz,)](
                node,
                self.sc,
                self.cid,
                tokens,
                i + 1,
                C=self.c,
                NC=self.nc,
                num_warps=4,
            )
        return tokens
