# Copyright (c) Meta Platforms, Inc. and affiliates.

"""The fused DFlash draft step over SGLang's draft KV pool for a batch of
requests in one launch sequence (one CUDA graph per batch size).

Each request reads its own page table row and sequence length. Projections
span the flattened batch; attention and its split reduction have a request axis.
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl
from torch import Tensor

from . import fast_kernels as fk
from .fast_dflash import _load_proj, _LOG2E, _qk_norm_rope
from .fast_kernels import _round_bf16
from .fast_paged_dflash import _masked_step, FastPagedDFlash


@triton.jit
def _linear_b_kernel(
    X,
    x_stride,
    W,
    w_stride,
    Y,
    y_stride,
    M,
    N,
    KSPLIT: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLIT: tl.constexpr,
    GLU: tl.constexpr,
    UP: tl.constexpr,
    PV,
    PI,
    ARGMAX: tl.constexpr,
):
    """``fast_kernels._linear_kernel`` on row tile ``program_id(0)`` (rows
    ``[BM * tile, BM * tile + BM)``); programs (tile, column block, K slice)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    if GLU:
        acc_up = tl.zeros((BM, BN), dtype=tl.float32)
    k0 = pid_k * KSPLIT
    for kk in tl.range(k0, k0 + KSPLIT, BK):
        ks = kk + tl.arange(0, BK)
        x = tl.load(
            X + rows[:, None] * x_stride + ks[None, :],
            mask=rows[:, None] < M,
            other=0.0,
        )
        w = tl.load(
            W + cols[:, None] * w_stride + ks[None, :],
            mask=cols[:, None] < N,
            other=0.0,
        )
        acc += tl.dot(x, tl.trans(w))
        if GLU:
            wu = tl.load(
                W + (UP + cols)[:, None] * w_stride + ks[None, :],
                mask=cols[:, None] < N,
                other=0.0,
            )
            acc_up += tl.dot(x, tl.trans(wu))
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    if SPLIT == 1:
        if GLU:
            g = _round_bf16(acc)
            acc = _round_bf16(g * tl.sigmoid(g)) * _round_bf16(acc_up)
        out = acc.to(tl.bfloat16)
        tl.store(Y + rows[:, None] * y_stride + cols[None, :], out, mask=mask)
        if ARGMAX:
            val = tl.where(cols[None, :] < N, out.to(tl.float32), float("-inf"))
            best = tl.max(val, axis=1)
            at = tl.min(
                tl.where(val == best[:, None], cols[None, :], 2147483647), axis=1
            )
            nblk = tl.num_programs(1)
            tl.store(PV + rows * nblk + pid_n, best, mask=rows < M)
            tl.store(PI + rows * nblk + pid_n, at, mask=rows < M)
    else:
        tl.store(Y + (pid_k * M + rows[:, None]) * N + cols[None, :], acc, mask=mask)


TILE = 16  # the batch-1 launch's BM at 16 rows (one request's block)
# For at least four requests, try to share weight tiles across more rows.
_BM_OK: dict[tuple[Any, ...], int] = {}


def _launch_linear(
    key: tuple[Any, ...], m: int, n_blocks: int, nsplit: int, *args: Any, **kw: Any
) -> None:
    cands = [64, 32, 16] if m >= 64 else [TILE]
    if key in _BM_OK:
        cands = [_BM_OK[key]]
    for i, bm in enumerate(cands):
        try:
            _linear_b_kernel[(triton.cdiv(m, bm), n_blocks, nsplit)](*args, BM=bm, **kw)
        except triton.runtime.errors.OutOfResources:
            if i == len(cands) - 1:
                raise
            continue
        _BM_OK[key] = bm
        return


def linear_b(
    x: Tensor,
    weight: Tensor,
    *,
    glu: bool = False,
    split: bool = False,
    config: Any = None,
) -> Tensor:
    """``fast_kernels.linear`` for ``M = B * 16`` rows, tiled along M."""
    m, k = x.shape
    n = weight.shape[0] // 2 if glu else weight.shape[0]
    kind = "glu" if glu else ("split" if split else "wide")
    bn, bk, nsplit, warps, stages = config or fk._linear_config(kind, n, k)
    if not split:
        nsplit = 1
    assert k % (nsplit * bk) == 0 and x.stride(1) == 1 and weight.stride(1) == 1
    assert m % TILE == 0
    if split:
        y = torch.empty(nsplit, m, n, device=x.device, dtype=torch.float32)
    else:
        y = torch.empty(m, n, device=x.device, dtype=torch.bfloat16)
    _launch_linear(
        (kind, n, k, m >= 64),
        m,
        triton.cdiv(n, bn),
        nsplit,
        x,
        x.stride(0),
        weight,
        weight.stride(0),
        y,
        y.stride(-2),
        m,
        n,
        KSPLIT=k // nsplit,
        BN=bn,
        BK=bk,
        SPLIT=nsplit,
        GLU=glu,
        UP=n if glu else 0,
        PV=y,
        PI=y,
        ARGMAX=False,
        num_warps=warps,
        num_stages=stages,
    )
    return y


def linear_argmax_b(x: Tensor, weight: Tensor) -> tuple[Tensor, Tensor]:
    """``fast_kernels.linear_argmax`` (no vocab map) for ``M = B * 16`` rows."""
    m, k = x.shape
    n = weight.shape[0]
    bn, bk, _, warps, stages = fk._linear_config("wide", n, k)
    assert k % bk == 0 and x.stride(1) == 1 and weight.stride(1) == 1
    assert m % TILE == 0
    nblk = triton.cdiv(n, bn)
    y = torch.empty(m, n, device=x.device, dtype=torch.bfloat16)
    pv = torch.empty(m, nblk, device=x.device, dtype=torch.float32)
    pi = torch.empty(m, nblk, device=x.device, dtype=torch.int32)
    _launch_linear(
        ("argmax", n, k, m >= 64),
        m,
        nblk,
        1,
        x,
        x.stride(0),
        weight,
        weight.stride(0),
        y,
        y.stride(0),
        m,
        n,
        KSPLIT=k,
        BN=bn,
        BK=bk,
        SPLIT=1,
        GLU=False,
        UP=0,
        PV=pv,
        PI=pi,
        ARGMAX=True,
        num_warps=warps,
        num_stages=stages,
    )
    ids = torch.empty(m, device=x.device, dtype=torch.int64)
    fk._argmax_final_kernel[(m,)](
        pv,
        pi,
        ids,
        ids,
        NB=nblk,
        BLOCK=triton.next_power_of_2(nblk),
        HAS_VOCAB=False,
    )
    return y, ids


@triton.jit
def _qkv_prep_b_kernel(
    QKV,
    qkv_stride,
    QN_W,
    KN_W,
    COS,
    SIN,
    Q_OUT,
    K_BLK,
    V_BLK,
    blk_b_stride,
    blk_head_stride,
    blk_row_stride,
    eps,
    H: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    C: tl.constexpr,
):
    """``fast_dflash._qkv_prep_kernel`` (bf16 q/k/v, context 0) for request
    ``program_id(1)``: its rows ``b * C ..`` of q/k/v and the rotary tables,
    ``Q_OUT [B, Hkv, G * C, D]``, block keys / values ``[B, Hkv, C, D]``."""
    head = tl.program_id(0)
    b = tl.program_id(1)
    G: tl.constexpr = H // HKV
    rows = tl.arange(0, C)
    cols = tl.arange(0, D)
    grow = b * C + rows
    if head < H + HKV:
        is_q = head < H
        w = QN_W if is_q else KN_W
        y = _qk_norm_rope(
            QKV,
            grow[:, None] * qkv_stride + head * D,
            0,
            w,
            COS,
            SIN,
            grow,
            cols,
            eps,
            1,
            D,
        ).to(tl.bfloat16)
        if is_q:
            dst = (
                Q_OUT
                + b * (HKV * G * C * D)
                + ((head // G) * G * C + (head % G) * C + rows)[:, None] * D
            )
            tl.store(dst + cols[None, :], y)
        else:
            kv = head - H
            dst = (
                K_BLK
                + b * blk_b_stride
                + kv * blk_head_stride
                + rows[:, None] * blk_row_stride
            )
            tl.store(dst + cols[None, :], y)
    else:
        kv = head - H - HKV
        val = _load_proj(
            QKV,
            grow[:, None] * qkv_stride + head * D + cols[None, :],
            0,
            1,
        )
        dst = (
            V_BLK
            + b * blk_b_stride
            + kv * blk_head_stride
            + rows[:, None] * blk_row_stride
        )
        tl.store(dst + cols[None, :], val.to(tl.bfloat16))


@triton.jit
def _paged_dflash_attn_b_kernel(
    Q,
    KP,
    VP,
    pool_row,
    pool_head,
    KB,
    VB,
    blk_b,
    blk_head,
    blk_row,
    R2T,
    r2t_stride,
    REQ,
    TLEN,
    window,
    PM,
    PL,
    PO,
    qk_scale,
    HKV: tl.constexpr,
    G: tl.constexpr,
    C: tl.constexpr,
    D: tl.constexpr,
    BN: tl.constexpr,
    NSPLIT: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    """``fast_paged_dflash._paged_dflash_attn_kernel`` for request
    ``program_id(2)``: its queries / block keys, its ``req_to_token`` row
    ``REQ[b]`` and context length ``TLEN[b]``; partials ``[B, Hkv, NSPLIT, ..]``."""
    kvh = tl.program_id(0)
    split = tl.program_id(1)
    b = tl.program_id(2)
    R: tl.constexpr = G * C
    Q += b * (HKV * R * D)
    KB += b * blk_b
    VB += b * blk_b
    LOC = R2T + tl.load(REQ + b).to(tl.int64) * r2t_stride
    T = tl.load(TLEN + b)
    start_key = tl.maximum(T - window, 0)
    n_ctx = T - start_key
    total = n_ctx + C
    chunk = tl.cdiv(tl.cdiv(total, NSPLIT), BN) * BN
    lo = split * chunk
    hi = tl.minimum(lo + chunk, total)
    rows = tl.arange(0, R)
    cols = tl.arange(0, D)
    brow = rows % C
    q = tl.load(Q + (kvh * R + rows)[:, None] * D + cols[None, :])
    m = tl.full((R,), float("-inf"), tl.float32)
    lsum = tl.zeros((R,), dtype=tl.float32)
    acc = tl.zeros((R, D), dtype=tl.float32)
    for kb in tl.range(lo, hi, BN):
        idx = kb + tl.arange(0, BN)
        live = idx < hi
        ctx = live & (idx < n_ctx)
        own = live & (idx >= n_ctx)
        loc = tl.load(LOC + start_key + idx, mask=ctx, other=0).to(tl.int64)
        k = tl.load(
            KP + loc[:, None] * pool_row + kvh * pool_head + cols[None, :],
            mask=ctx[:, None],
            other=0.0,
        ) + tl.load(
            KB + kvh * blk_head + (idx - n_ctx)[:, None] * blk_row + cols[None, :],
            mask=own[:, None],
            other=0.0,
        )
        v = tl.load(
            VP + loc[:, None] * pool_row + kvh * pool_head + cols[None, :],
            mask=ctx[:, None],
            other=0.0,
        ) + tl.load(
            VB + kvh * blk_head + (idx - n_ctx)[:, None] * blk_row + cols[None, :],
            mask=own[:, None],
            other=0.0,
        )
        in_win = ctx[None, :] & (
            (start_key + idx)[None, :] >= (T - window + brow)[:, None]
        )
        if CAUSAL:
            ok = in_win | (own[None, :] & ((idx - n_ctx)[None, :] <= brow[:, None]))
        else:
            ok = in_win | own[None, :]
        m, lsum, acc = _masked_step(q, k, v, m, lsum, acc, ok, qk_scale)
    out = ((b * HKV + kvh) * NSPLIT + split) * R + rows
    tl.store(PM + out, m)
    tl.store(PL + out, lsum)
    tl.store(PO + out[:, None] * D + cols[None, :], acc)


@triton.jit
def _attn_combine_b_kernel(
    PM,
    PL,
    PO,
    OUT,
    out_stride,
    D: tl.constexpr,
    G: tl.constexpr,
    C: tl.constexpr,
    HKV: tl.constexpr,
    NSPLIT: tl.constexpr,
):
    """``fast_dflash._attn_combine_kernel`` (fp32 partials, ``SPLITS =
    NSPLIT``) for request ``program_id(2)``."""
    row = tl.program_id(0)
    head = tl.program_id(1)
    b = tl.program_id(2)
    off = b * (HKV * NSPLIT * G * C)
    cols = tl.arange(0, D)
    kvh = head // G
    r = (head % G) * C + row
    sp = tl.arange(0, NSPLIT)
    live = sp < NSPLIT
    at = off + (kvh * NSPLIT + sp) * (G * C) + r
    ms = tl.load(PM + at, mask=live, other=float("-inf"))
    ls = tl.load(PL + at, mask=live, other=0.0)
    top = tl.max(ms, axis=0)
    wts = tl.where(live, tl.exp2(ms - top), 0.0)
    part = tl.load(
        PO + at[:, None] * D + cols[None, :], mask=live[:, None], other=0.0
    ).to(tl.float32)
    att = tl.sum(wts[:, None] * part, axis=0) / tl.sum(wts * ls, axis=0)
    tl.store(OUT + (b * C + row) * out_stride + head * D + cols, att.to(tl.bfloat16))


def paged_block_attention_b(
    qkv: Tensor,
    cos: Tensor,
    sin: Tensor,
    q_norm_w: Tensor,
    k_norm_w: Tensor,
    k_pool: Tensor,
    v_pool: Tensor,
    k_blk: Tensor,
    v_blk: Tensor,
    r2t: Tensor,
    req: Tensor,
    t_len: Tensor,
    window: int,
    *,
    heads: int,
    kv_heads: int,
    eps: float,
    scale: float,
    causal: bool,
    nsplit: int = 32,
    bn: int = 64,
) -> Tensor:
    """``paged_block_attention`` for ``B`` requests: ``qkv [B * C, ..]`` bf16,
    ``k_blk, v_blk [>= B, Hkv, C, d]``, ``r2t`` SGLang's ``req_to_token``,
    ``req [B]`` its rows, ``t_len [B]`` int32 -> ``[B * C, H * d]`` bf16."""
    assert qkv.dim() == 2
    bsz = req.shape[0]
    c = k_blk.shape[2]
    d = k_pool.shape[-1]
    g = heads // kv_heads
    dev = qkv.device
    assert k_pool.stride() == v_pool.stride() and k_pool.stride(2) == 1
    assert k_blk.is_contiguous() and v_blk.is_contiguous() and r2t.stride(1) == 1
    q = torch.empty(bsz, kv_heads, g * c, d, device=dev, dtype=torch.bfloat16)
    _qkv_prep_b_kernel[(heads + 2 * kv_heads, bsz)](
        qkv,
        qkv.stride(0),
        q_norm_w,
        k_norm_w,
        cos,
        sin,
        q,
        k_blk,
        v_blk,
        k_blk.stride(0),
        k_blk.stride(1),
        k_blk.stride(2),
        eps,
        H=heads,
        HKV=kv_heads,
        D=d,
        C=c,
        num_warps=4,
    )
    pm = torch.empty(bsz, kv_heads, nsplit, g * c, device=dev, dtype=torch.float32)
    pl = torch.empty_like(pm)
    po = torch.empty(bsz, kv_heads, nsplit, g * c, d, device=dev, dtype=torch.float32)
    _paged_dflash_attn_b_kernel[(kv_heads, nsplit, bsz)](
        q,
        k_pool,
        v_pool,
        k_pool.stride(0),
        k_pool.stride(1),
        k_blk,
        v_blk,
        k_blk.stride(0),
        k_blk.stride(1),
        k_blk.stride(2),
        r2t,
        r2t.stride(0),
        req,
        t_len,
        window,
        pm,
        pl,
        po,
        scale * _LOG2E,
        HKV=kv_heads,
        G=g,
        C=c,
        D=d,
        BN=bn,
        NSPLIT=nsplit,
        CAUSAL=causal,
        num_warps=4,
        num_stages=2,
    )
    out = torch.empty(bsz * c, heads * d, device=dev, dtype=torch.bfloat16)
    _attn_combine_b_kernel[(c, heads, bsz)](
        pm,
        pl,
        po,
        out,
        out.stride(0),
        D=d,
        G=g,
        C=c,
        HKV=kv_heads,
        NSPLIT=nsplit,
        num_warps=4,
    )
    return out


class FastPagedDFlashB:
    """``FastPagedDFlash``'s trunk and full LM head for up to ``max_b``
    requests (its weights; own block K/V buffers ``[max_b, Hkv, C, d]``)."""

    def __init__(self, base: FastPagedDFlash, max_b: int) -> None:
        fd = base.fd
        if fd.vocab is not None:
            raise NotImplementedError("batched fused DFlash: no vocabulary map")
        if fd.qkv_config[2] != 1:
            raise NotImplementedError("batched fused DFlash: unsplit q/k/v GEMM")
        self.fd, self.nsplit = fd, base.nsplit
        c = base.k_blk[0].shape[2]
        dev = base.k_blk[0].device
        self.k_blk = [
            torch.zeros(
                max_b, fd.kv_heads, c, fd.head_dim, device=dev, dtype=torch.bfloat16
            )
            for _ in fd.layers
        ]
        self.v_blk = [torch.zeros_like(t) for t in self.k_blk]

    @torch.inference_mode()
    def trunk(
        self,
        token_ids: Tensor,
        positions: Tensor,
        k_pools: list[Tensor],
        v_pools: list[Tensor],
        r2t: Tensor,
        req: Tensor,
        t_len: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """``token_ids, positions [B * C]``, ``req, t_len [B]`` -> ``(x,
        pending)`` over ``B * C`` rows (``FastPagedDFlash.trunk``)."""
        fd = self.fd
        x, h, cos, sin = fd.embed_stage(token_ids, positions)
        pending = None
        for i, lay in enumerate(fd.layers):
            if h is None:
                h, x = fk.rms_norm(
                    pending, lay.in_w, lay.in_eps, round_first=True, residual=x
                )
            qkv = linear_b(h, lay.qkv, config=fd.qkv_config)
            o = paged_block_attention_b(
                qkv,
                cos,
                sin,
                lay.q_norm_w,
                lay.k_norm_w,
                k_pools[i],
                v_pools[i],
                self.k_blk[i],
                self.v_blk[i],
                r2t,
                req,
                t_len,
                lay.window,
                heads=fd.heads,
                kv_heads=fd.kv_heads,
                eps=lay.qk_eps,
                scale=fd.scale,
                causal=lay.causal,
                nsplit=self.nsplit,
            )
            h = None
            o_part = linear_b(o, lay.o_w, split=True)
            h2, x = fk.rms_norm(
                o_part, lay.post_w, lay.post_eps, round_first=True, residual=x
            )
            act = linear_b(h2, lay.gate_up, glu=True)
            pending = linear_b(act, lay.down_w, split=True)
        return x, pending

    @torch.inference_mode()
    def head(self, x: Tensor, pending: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """``FastDFlashDraft.head_stage`` (full vocabulary) over ``B * C`` rows."""
        fd = self.fd
        hidden, _ = fk.rms_norm(
            pending, fd.norm_w, fd.norm_eps, round_first=True, residual=x
        )
        logits, drafts = linear_argmax_b(hidden, fd.lm_w)
        return hidden, logits, drafts
