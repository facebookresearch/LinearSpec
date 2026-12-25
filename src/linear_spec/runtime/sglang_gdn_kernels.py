# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Paged attention and copy pointer on SGLang's target KV pools.

All reads go through req_to_token. The draft writes the block's own KV
into the request's reserved verification slots. The target overwrites
those slots before any prefix is committed."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from .fast_kernels import _ATTN_BN, _ATTN_STAGES, _ATTN_WARPS, _rope_norm, _round_bf16


@triton.jit
def _attn_prep_paged_kernel(
    QKV,
    qkv_stride,
    QN_W,
    KN_W,
    LAG_W,
    INV_FREQ,
    POS,
    Q_OUT,
    K_CACHE,
    V_CACHE,
    cache_head_stride,
    cache_row_stride,
    LAG_OUT,
    T_PTR,
    R2T,
    r2t_stride,
    RIDX_PTR,
    eps,
    lag_eps,
    H: tl.constexpr,
    HKV: tl.constexpr,
    HLAG: tl.constexpr,
    D: tl.constexpr,
    ROT: tl.constexpr,
    C: tl.constexpr,
):
    T = tl.load(T_PTR)
    loc = R2T + tl.load(RIDX_PTR).to(tl.int64) * r2t_stride
    row = tl.program_id(0)
    head = tl.program_id(1)
    cols = tl.arange(0, D)
    pos = tl.load(POS + row)
    k_off = H * 2 * D
    v_off = k_off + HKV * D
    lag_off = v_off + HKV * D
    base = QKV + row * qkv_stride
    if head < H:
        y = _rope_norm(
            base + head * 2 * D, QN_W, eps, INV_FREQ, pos, cols, D, ROT, True, True
        )
        tl.store(Q_OUT + (head * C + row) * D + cols, y.to(tl.bfloat16))
    elif head < H + HKV:
        kv = head - H
        y = _rope_norm(
            base + k_off + kv * D, KN_W, eps, INV_FREQ, pos, cols, D, ROT, True, True
        )
        prow = tl.load(loc + T + row).to(tl.int64)
        dst = kv * cache_head_stride + prow * cache_row_stride + cols
        tl.store(K_CACHE + dst, y.to(tl.bfloat16))
    elif head < H + 2 * HKV:
        kv = head - H - HKV
        val = tl.load(base + v_off + kv * D + cols)
        prow = tl.load(loc + T + row).to(tl.int64)
        dst = kv * cache_head_stride + prow * cache_row_stride + cols
        tl.store(V_CACHE + dst, val)
    else:
        if row == 0:
            lag = head - H - 2 * HKV
            y = _rope_norm(
                base + lag_off + lag * D,
                LAG_W,
                lag_eps,
                INV_FREQ,
                pos,
                cols,
                D,
                ROT,
                False,
                False,
            )
            tl.store(LAG_OUT + lag * D + cols, y.to(tl.bfloat16))


@triton.jit
def _block_attn_paged_kernel(
    Q,
    K_CACHE,
    V_CACHE,
    cache_head_stride,
    cache_row_stride,
    LAG,
    PM,
    PL,
    PO,
    SCORES,
    CAND_V,
    CAND_I,
    T_PTR,
    R2T,
    r2t_stride,
    RIDX_PTR,
    scale,
    G: tl.constexpr,
    C: tl.constexpr,
    D: tl.constexpr,
    BN: tl.constexpr,
    CH: tl.constexpr,
    NSPLIT: tl.constexpr,
    TOPK: tl.constexpr,
):
    T = tl.load(T_PTR)
    loc = R2T + tl.load(RIDX_PTR).to(tl.int64) * r2t_stride
    kvh = tl.program_id(0)
    split = tl.program_id(1)
    R: tl.constexpr = G * C
    rows = tl.arange(0, R)
    cols = tl.arange(0, D)
    q = tl.load(Q + (kvh * R + rows)[:, None] * D + cols[None, :])
    lrow = tl.arange(0, 16)
    lag = tl.load(
        LAG + kvh * D + lrow[:, None] * 0 + cols[None, :],
        mask=lrow[:, None] == 0,
        other=0.0,
    )
    m = tl.full((R,), float("-inf"), tl.float32)
    lsum = tl.zeros((R,), dtype=tl.float32)
    acc = tl.zeros((R, D), dtype=tl.float32)
    lim = T + rows % C
    start = split * CH
    end = tl.minimum(start + CH, T + C)
    base_k = K_CACHE + kvh * cache_head_stride
    base_v = V_CACHE + kvh * cache_head_stride
    for kb in tl.range(start, end, BN):
        keys = kb + tl.arange(0, BN)
        live = keys < end
        prow = tl.load(loc + keys, mask=live, other=0).to(tl.int64)
        k = tl.load(
            base_k + prow[:, None] * cache_row_stride + cols[None, :],
            mask=live[:, None],
            other=0.0,
        )
        s = tl.dot(q, tl.trans(k)) * scale
        s = tl.where((keys[None, :] <= lim[:, None]) & live[None, :], s, float("-inf"))
        m_new = tl.maximum(m, tl.max(s, axis=1))
        m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp(s - m_use[:, None])
        alpha = tl.exp(m - m_use)
        lsum = lsum * alpha + tl.sum(p, axis=1)
        v = tl.load(
            base_v + prow[:, None] * cache_row_stride + cols[None, :],
            mask=live[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m = m_new
        sc = tl.sum(tl.where(lrow[:, None] == 0, tl.dot(lag, tl.trans(k)), 0.0), axis=0)
        sc = _round_bf16(_round_bf16(sc) * scale)
        sc = tl.where(keys < T, sc, float("-inf"))
        tl.store(SCORES + kvh * NSPLIT * CH + keys, sc, mask=keys < start + CH)
    out = (kvh * NSPLIT + split) * R + rows
    tl.store(PM + out, m)
    tl.store(PL + out, lsum)
    norm = tl.where(lsum > 0, 1.0 / lsum, 0.0)
    tl.store(
        PO + out[:, None] * D + cols[None, :], (acc * norm[:, None]).to(tl.bfloat16)
    )
    tl.debug_barrier()
    pos = start + tl.arange(0, CH)
    sc = tl.load(SCORES + kvh * NSPLIT * CH + pos, mask=pos < end, other=float("-inf"))
    sc = tl.where(pos < T, sc, float("-inf"))
    cand = (kvh * NSPLIT + split) * TOPK
    for i in tl.static_range(TOPK):
        best = tl.max(sc, axis=0)
        at = tl.min(tl.where(sc == best, pos, 2147483647), axis=0)
        tl.store(CAND_V + cand + i, best)
        tl.store(CAND_I + cand + i, at)
        sc = tl.where(pos == at, float("-inf"), sc)


@triton.jit
def _attn_out_paged_kernel(
    PM,
    PL,
    PO,
    CAND_V,
    CAND_I,
    V_CACHE,
    cache_head_stride,
    cache_row_stride,
    GATE,
    gate_stride,
    OUT,
    out_stride,
    T_PTR,
    R2T,
    r2t_stride,
    RIDX_PTR,
    D: tl.constexpr,
    G: tl.constexpr,
    C: tl.constexpr,
    NSPLIT: tl.constexpr,
    SPLITS: tl.constexpr,
    TOPK: tl.constexpr,
    NCAND: tl.constexpr,
    HLAG: tl.constexpr,
    H: tl.constexpr,
):
    T = tl.load(T_PTR)
    row = tl.program_id(0)
    head = tl.program_id(1)
    cols = tl.arange(0, D)
    if head < H:
        kvh = head // G
        r = (head % G) * C + row
        sp = tl.arange(0, SPLITS)
        live = sp < NSPLIT
        at_split = (kvh * NSPLIT + sp) * (G * C) + r
        ms = tl.load(PM + at_split, mask=live, other=float("-inf"))
        ls = tl.load(PL + at_split, mask=live, other=0.0)
        top = tl.max(ms, axis=0)
        wts = tl.where(ls > 0, ls * tl.exp(ms - top), 0.0)
        part = tl.load(
            PO + at_split[:, None] * D + cols[None, :], mask=live[:, None], other=0.0
        )
        att = tl.sum(wts[:, None] * part.to(tl.float32), axis=0) / tl.sum(wts, axis=0)
        att = _round_bf16(att)
        g = tl.load(GATE + row * gate_stride + head * 2 * D + D + cols).to(tl.float32)
        sig = _round_bf16(tl.sigmoid(g))
        tl.store(OUT + row * out_stride + head * D + cols, (att * sig).to(tl.bfloat16))
    else:
        loc = R2T + tl.load(RIDX_PTR).to(tl.int64) * r2t_stride
        lag = head - H
        ci = tl.arange(0, NCAND)
        have = ci < NSPLIT * TOPK
        cand_v = tl.load(
            CAND_V + lag * NSPLIT * TOPK + ci, mask=have, other=float("-inf")
        )
        cand_i = tl.load(CAND_I + lag * NSPLIT * TOPK + ci, mask=have, other=2147483647)
        tops = tl.full((TOPK,), float("-inf"), tl.float32)
        ats = tl.zeros((TOPK,), dtype=tl.int32)
        ks = tl.arange(0, TOPK)
        for i in tl.static_range(TOPK):
            best = tl.max(cand_v, axis=0)
            at = tl.min(tl.where(cand_v == best, cand_i, 2147483647), axis=0)
            tops = tl.where(ks == i, best, tops)
            ats = tl.where(ks == i, at, ats)
            cand_v = tl.where((cand_i == at) & (cand_v == best), float("-inf"), cand_v)
        src = ats + row
        ok = (src < T) & (tops > float("-inf"))
        logits = tl.where(ok, tops, float("-inf"))
        top = tl.max(logits, axis=0)
        e = tl.where(ok, tl.exp(logits - top), 0.0)
        total = tl.sum(e, axis=0)
        w = _round_bf16(tl.where(total > 0, e / total, 0.0))
        prow = tl.load(loc + src, mask=ok, other=0).to(tl.int64)
        vals = tl.load(
            V_CACHE
            + lag * cache_head_stride
            + prow[:, None] * cache_row_stride
            + cols[None, :],
            mask=ok[:, None],
            other=0.0,
        ).to(tl.float32)
        read = tl.sum(w[:, None] * vals, axis=0)
        tl.store(OUT + row * out_stride + H * D + lag * D + cols, read.to(tl.bfloat16))


class PagedKV:
    """Where a request's A31 context lives: the pool's key / value buffers
    ``[rows, Hkv, d]``, ``req_to_token [reqs, max_len]`` (int32) and a device
    scalar with the request's row in it."""

    def __init__(
        self, k_buf: Tensor, v_buf: Tensor, req_to_token: Tensor, ridx: Tensor
    ) -> None:
        assert k_buf.shape == v_buf.shape and k_buf.stride() == v_buf.stride()
        assert k_buf.dim() == 3 and k_buf.stride(2) == 1
        assert req_to_token.dtype == torch.int32 and req_to_token.stride(1) == 1
        self.k, self.v, self.r2t, self.ridx = k_buf, v_buf, req_to_token, ridx
        self.head_stride, self.row_stride = k_buf.stride(1), k_buf.stride(0)


def paged_attn_prep(
    qkv: Tensor,
    q_norm_w: Tensor,
    k_norm_w: Tensor,
    lag_norm_w: Tensor,
    inv_freq: Tensor,
    positions: Tensor,
    kv: PagedKV,
    t_ptr: Tensor,
    *,
    heads: int,
    kv_heads: int,
    lag_heads: int,
    head_dim: int,
    eps: float,
    lag_eps: float,
) -> tuple[Tensor, Tensor]:
    c = qkv.shape[0]
    q = torch.empty(1, heads, c, head_dim, device=qkv.device, dtype=torch.bfloat16)
    lag = torch.empty(lag_heads, head_dim, device=qkv.device, dtype=torch.bfloat16)
    _attn_prep_paged_kernel[(c, heads + 2 * kv_heads + lag_heads)](
        qkv,
        qkv.stride(0),
        q_norm_w,
        k_norm_w,
        lag_norm_w,
        inv_freq,
        positions,
        q,
        kv.k,
        kv.v,
        kv.head_stride,
        kv.row_stride,
        lag,
        t_ptr,
        kv.r2t,
        kv.r2t.stride(0),
        kv.ridx,
        eps,
        lag_eps,
        H=heads,
        HKV=kv_heads,
        HLAG=lag_heads,
        D=head_dim,
        ROT=2 * inv_freq.shape[0],
        C=c,
        num_warps=2,
    )
    return q, lag


def paged_attention_pointer(
    q: Tensor,
    lag_q: Tensor,
    kv: PagedKV,
    t_ptr: Tensor,
    qkv: Tensor,
    *,
    topk: int,
    scale: float,
    chunk: int,
    nsplit: int,
) -> Tensor:
    _, heads, c, d = q.shape
    hkv = kv.k.shape[1]
    hlag = lag_q.shape[0]
    g = heads // hkv
    dev = q.device
    pm = torch.empty(hkv, nsplit, g * c, device=dev, dtype=torch.float32)
    pl = torch.empty(hkv, nsplit, g * c, device=dev, dtype=torch.float32)
    po = torch.empty(hkv, nsplit, g * c, d, device=dev, dtype=torch.bfloat16)
    scores = torch.empty(hkv, nsplit * chunk, device=dev, dtype=torch.float32)
    cand_v = torch.empty(hkv, nsplit * topk, device=dev, dtype=torch.float32)
    cand_i = torch.empty(hkv, nsplit * topk, device=dev, dtype=torch.int32)
    _block_attn_paged_kernel[(hkv, nsplit)](
        q,
        kv.k,
        kv.v,
        kv.head_stride,
        kv.row_stride,
        lag_q,
        pm,
        pl,
        po,
        scores,
        cand_v,
        cand_i,
        t_ptr,
        kv.r2t,
        kv.r2t.stride(0),
        kv.ridx,
        scale,
        G=g,
        C=c,
        D=d,
        BN=_ATTN_BN,
        CH=chunk,
        NSPLIT=nsplit,
        TOPK=topk,
        num_warps=_ATTN_WARPS,
        num_stages=_ATTN_STAGES,
    )
    out = torch.empty(c, (heads + hlag) * d, device=dev, dtype=torch.bfloat16)
    _attn_out_paged_kernel[(c, heads + hlag)](
        pm,
        pl,
        po,
        cand_v,
        cand_i,
        kv.v,
        kv.head_stride,
        kv.row_stride,
        qkv,
        qkv.stride(0),
        out,
        out.stride(0),
        t_ptr,
        kv.r2t,
        kv.r2t.stride(0),
        kv.ridx,
        D=d,
        G=g,
        C=c,
        NSPLIT=nsplit,
        SPLITS=triton.next_power_of_2(nsplit),
        TOPK=topk,
        NCAND=triton.next_power_of_2(nsplit * topk),
        HLAG=hlag,
        H=heads,
        num_warps=4,
    )
    return out
