# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Batched LinearSpec kernels for 16-row Qwen3.5-4B draft blocks.

The GDN copies read the KV-transposed recurrent states and convolution
histories directly from the target pools. The causal attention copy keeps
one split plan per request, including the reduction width of that plan.
Only live requests can write the verification tail. The final norm shifts
rows *within* each request before the LM projection.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from .fast_kernels import (
    _ATTN_BN,
    _ATTN_STAGES,
    _ATTN_WARPS,
    _linear_config,
    _rope_norm,
    _round_bf16,
    _softplus,
)

from .sglang_gdn import BLOCK
from .sglang_gdn_kernels import PagedKV


@triton.jit
def _check_reservations(
    T,
    ANCHOR,
    RIDX,
    MIDX,
    UPPER,
    DELTA,
    R2T,
    TAIL,
    OK,
    t_stride,
    a_stride,
    r_stride,
    m_stride,
    nreq,
    width,
    nslot,
    nrow,
    max_t,
):
    """Check live metadata before narrowing lengths or dereferencing a pool.

    Mark the live verification rows so we can reject colliding reservations
    and writes into any active prefix. No writes to the target pools here.
    """
    b = tl.program_id(0)
    r = tl.load(RIDX + b * r_stride).to(tl.int64)
    m = tl.load(MIDX + b * m_stride)
    t = tl.load(T + b * t_stride).to(tl.int64)
    a = tl.load(ANCHOR + b * a_stride)
    other = tl.arange(0, 32)
    live = other < b
    same_r = tl.load(RIDX + other * r_stride, live, -1) == r
    same_m = tl.load(MIDX + other * m_stride, live, -1) == m
    duplicate = tl.sum(((same_r | same_m) & live).to(tl.int32), 0) != 0
    valid = (r >= 0) & (r < nreq) & (m >= 0) & (m < nslot)
    valid &= (a >= 0) & (a < 248320) & (t >= 1) & (t <= max_t)
    valid &= (t <= width - 16) & (t <= tl.load(UPPER + b))
    if DELTA is not None:
        # UPPER can exceed the actual T. The lifted text key must still have
        # a nonnegative rotary coordinate; the reservation uses unshifted T.
        valid &= t - 1 + tl.load(DELTA + b) >= 0
    if (valid == 0) | duplicate:
        tl.atomic_xchg(OK, 0)
        return
    loc = tl.load(R2T + r * width + t + tl.arange(0, 16))
    inside = (loc >= 0) & (loc < nrow)
    old = tl.atomic_xchg(TAIL + loc, 1, mask=inside)
    if tl.sum(tl.where(inside, old, 1), 0) != 0:
        tl.atomic_xchg(OK, 0)


@triton.jit
def _check_prefix(T, RIDX, R2T, HIST, TAIL, OK, t_stride, r_stride, width, hw, nrow):
    if tl.load(OK) == 0:
        return
    b = tl.program_id(0)
    r = tl.load(RIDX + b * r_stride).to(tl.int64)
    t = tl.load(T + b * t_stride)
    pos = tl.program_id(1) * 1024 + tl.arange(0, 1024)
    live = pos < t
    page = tl.load(R2T + r * width + pos, mask=live, other=0)
    token = tl.load(HIST + r * hw + pos, mask=live, other=0)
    inside = (page >= 0) & (page < nrow)
    marked = tl.load(TAIL + page, mask=live & inside, other=0)
    bad = (marked != 0) | (inside == 0) | (token < 0) | (token >= 248320)
    if tl.sum(bad.to(tl.int32), 0) != 0:
        tl.atomic_xchg(OK + 1, 0)


def check_inputs(
    t: Tensor,
    anchor: Tensor,
    ridx: Tensor,
    midx: Tensor,
    upper: Tensor,
    r2t: Tensor,
    history: Tensor,
    tail: Tensor,
    ok: Tensor,
    slots: int,
    max_t: int,
    longest: int,
    *,
    delta: Tensor | None = None,
) -> None:
    """Stream-ordered checks; no device-to-host read in the serving loop."""
    bs = t.numel()
    if delta is not None and (
        delta.ndim != 1
        or delta.numel() < bs
        or not delta.is_contiguous()
        or delta.device != t.device
        or delta.dtype != torch.int32
    ):
        raise ValueError("Expected a packed M-RoPE control row covering the live batch")
    tail.zero_()
    ok.fill_(1)
    _check_reservations[(bs,)](
        t,
        anchor,
        ridx,
        midx,
        upper,
        delta,
        r2t,
        tail,
        ok,
        t.stride(0),
        anchor.stride(0),
        ridx.stride(0),
        midx.stride(0),
        r2t.shape[0],
        r2t.shape[1],
        slots,
        tail.numel(),
        max_t,
        num_warps=1,
    )
    _check_prefix[(bs, triton.cdiv(longest, 1024))](
        t,
        ridx,
        r2t,
        history,
        tail,
        ok,
        t.stride(0),
        ridx.stride(0),
        r2t.shape[1],
        history.shape[1],
        tail.numel(),
    )
    torch._assert_async(
        ok.all(), "Invalid LinearSpec lengths, ids, slots or KV reservations"
    )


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
):
    """``fast_kernels._linear_kernel`` (no argmax) over ``M`` rows: programs
    (column block x row block flattened, row block fastest so the programs that
    share a weight tile run together; K slice)."""
    pid = tl.program_id(0)
    pid_k = tl.program_id(1)
    num_m = tl.cdiv(M, BM)
    pid_m = pid % num_m
    pid_n = pid // num_m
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
        tl.store(
            Y + rows[:, None] * y_stride + cols[None, :], acc.to(tl.bfloat16), mask=mask
        )
    else:
        tl.store(Y + (pid_k * M + rows[:, None]) * N + cols[None, :], acc, mask=mask)


# SM80 tiles (BM, BN, BK, warps, stages) at <=32, <=64, <128 rows.
# Keep the split count (and the order of the partials) of the 16-row pass.
_WIDE = ((32, 128, 128, 4, 3), (64, 128, 128, 8, 3), (128, 128, 64, 8, 4))
_SPLIT = ((32, 64, 128, 8, 4), (64, 64, 128, 4, 4), (128, 64, 128, 8, 3))
_TILES = {
    ("wide", 12352, 2560): _WIDE,
    ("wide", 11264, 2560): _WIDE,
    ("wide", 248320, 2560): (
        (32, 128, 128, 8, 3),
        (64, 128, 128, 4, 2),
        (128, 256, 64, 8, 3),
    ),
    ("split", 2560, 4096): ((32, 64, 128, 8, 3), *_SPLIT[1:]),
    ("split", 2560, 5120): _SPLIT,
    ("split", 2560, 9216): _SPLIT,
    ("glu", 9216, 2560): (
        (32, 128, 64, 4, 4),
        (64, 32, 128, 4, 2),
        (128, 32, 64, 4, 3),
    ),
}


def linear_b(
    x: Tensor,
    weight: Tensor,
    *,
    glu: bool = False,
    split: bool = False,
) -> Tensor:
    """``fast_kernels.linear`` for any number of rows (bitwise the same rows)."""
    m, k = x.shape
    n = weight.shape[0] // 2 if glu else weight.shape[0]
    kind = "glu" if glu else ("split" if split else "wide")
    _, _, nsplit, _, _ = _linear_config(kind, n, k)
    if not split:
        nsplit = 1
    bm, bn, bk, warps, stages = _TILES[kind, n, k][int(m > 32) + int(m > 64)]
    if (
        weight.shape[1] != k
        or k % (nsplit * bk)
        or x.stride(1) != 1
        or weight.stride(1) != 1
    ):
        raise ValueError("Invalid batched projection layout")
    if split:
        out = torch.empty(nsplit, m, n, device=x.device, dtype=torch.float32)
    else:
        out = torch.empty(m, n, device=x.device, dtype=torch.bfloat16)
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn), nsplit)
    _linear_b_kernel[grid](
        x,
        x.stride(0),
        weight,
        weight.stride(0),
        out,
        out.stride(-2),
        m,
        n,
        KSPLIT=k // nsplit,
        BM=bm,
        BN=bn,
        BK=bk,
        SPLIT=nsplit,
        GLU=glu,
        UP=n if glu else 0,
        num_warps=warps,
        num_stages=stages,
    )
    return out


@triton.jit
def _rms_norm_shift_b_kernel(
    X,
    x_stride,
    split_stride,
    R,
    r_stride,
    RES_OUT,
    res_stride,
    W,
    Y,
    y_stride,
    eps,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NSPLIT: tl.constexpr,
    OFFSET: tl.constexpr,
    SHIFT: tl.constexpr,
    C: tl.constexpr,
):
    """``fast_kernels._rms_norm_kernel`` (with residual) where the row shift
    stays inside each request's ``C``-row block (row ``i`` of a block norms row
    ``max(i - SHIFT, 0)`` of the same block)."""
    row = tl.program_id(0)
    src = tl.maximum(row - SHIFT, (row // C) * C)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    x = tl.load(X + src * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
    if NSPLIT > 1:
        for s in tl.static_range(1, NSPLIT):
            x += tl.load(
                X + s * split_stride + src * x_stride + cols, mask=mask, other=0.0
            )
        x = _round_bf16(x)
    r = tl.load(R + src * r_stride + cols, mask=mask, other=0.0).to(tl.float32)
    x = _round_bf16(x + r)
    tl.store(RES_OUT + row * res_stride + cols, x.to(tl.bfloat16), mask=mask)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / D + eps)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    if OFFSET:
        w = w + 1.0
    y = x * rstd
    tl.store(Y + row * y_stride + cols, (y * w).to(tl.bfloat16), mask=mask)


def rms_norm_shift_b(
    x: Tensor,
    weight: Tensor,
    eps: float,
    residual: Tensor,
    *,
    offset: bool = True,
    shift: int = 1,
) -> tuple[Tensor, Tensor]:
    """``fast_kernels.rms_norm(x, w, eps, offset=..., residual=..., shift=...)``
    with the shift applied per 16-row block -> ``(normed, sum)``."""
    nsplit = x.shape[0] if x.dim() == 3 else 1
    m, d = x.shape[-2:]
    out = torch.empty(m, d, device=x.device, dtype=torch.bfloat16)
    res_out = torch.empty(m, d, device=x.device, dtype=torch.bfloat16)
    _rms_norm_shift_b_kernel[(m,)](
        x,
        x.stride(-2),
        x.stride(0) if nsplit > 1 else 0,
        residual,
        residual.stride(0),
        res_out,
        res_out.stride(0),
        weight,
        out,
        out.stride(0),
        eps,
        D=d,
        BLOCK_D=triton.next_power_of_2(d),
        NSPLIT=nsplit,
        OFFSET=offset,
        SHIFT=shift,
        C=BLOCK,
        num_warps=8,
    )
    return out, res_out


# ------------------------------------------------------------------ gdn_core


@triton.jit
def _conv_silu_s(
    HIST,
    h_row,
    h_col,
    PROJ,
    proj_stride,
    CONV_W,
    col0,
    rows,
    cols,
    KCONV: tl.constexpr,
):
    """``fast_kernels._conv_silu`` with a strided history (``h_row`` between the
    history rows, ``h_col`` between columns: SGLang's conv state is
    ``[conv_dim, K - 1]``, i.e. ``h_row = 1``, ``h_col = K - 1``)."""
    C: tl.constexpr = rows.shape[0]
    WR: tl.constexpr = 2 * C
    wr = tl.arange(0, WR)
    hist_row = wr < KCONV - 1
    own_row = (wr >= KCONV - 1) & (wr < KCONV - 1 + C)
    window = tl.load(
        HIST + wr[:, None] * h_row + (col0 + cols[None, :]) * h_col,
        mask=hist_row[:, None],
        other=0.0,
    ) + tl.load(
        PROJ + (wr - (KCONV - 1))[:, None] * proj_stride + col0 + cols[None, :],
        mask=own_row[:, None],
        other=0.0,
    )
    acc = tl.zeros((C, cols.shape[0]), dtype=tl.float32)
    for j in tl.static_range(KCONV):
        select = tl.where(wr[None, :] == rows[:, None] + j, 1.0, 0.0).to(window.dtype)
        w = tl.load(CONV_W + (col0 + cols) * KCONV + j).to(tl.float32)
        acc += tl.dot(select, window) * w[None, :]
    return _round_bf16(acc * tl.sigmoid(acc))


@triton.jit
def _gdn_core_b_kernel(
    CONV_POOL,
    conv_slot,
    conv_row,
    conv_col,
    PROJ,
    proj_stride,
    CONV_W,
    A_LOG,
    DT_BIAS,
    S_POOL,
    s_slot,
    s_head,
    s_k,
    s_v,
    MIDX,
    NORM_W,
    OUT,
    out_stride,
    eps,
    scale,
    C: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    HK: tl.constexpr,
    HV: tl.constexpr,
    KCONV: tl.constexpr,
    Z_OFF: tl.constexpr,
    B_OFF: tl.constexpr,
    A_OFF: tl.constexpr,
    SMALL_DOT: tl.constexpr,
):
    """``fast_kernels._gdn_core_kernel`` for program (value head h, request b):
    the request's block rows ``b * C ..`` of PROJ / OUT; its recurrent state and
    conv history read in place at mamba slot ``MIDX[b]`` (element (k, v) of head h
    at ``s_head * h + s_k * k + s_v * v``; history row t, column c at
    ``conv_row * t + conv_col * c``)."""
    h = tl.program_id(0)
    bq = tl.program_id(1)
    slot = tl.load(MIDX + bq).to(tl.int64)
    HIST = CONV_POOL + slot * conv_slot
    S0 = S_POOL + slot * s_slot + h * s_head
    PROJ += bq * C * proj_stride
    OUT += bq * C * out_stride
    kh = h // (HV // HK)
    rows = tl.arange(0, C)
    ck = tl.arange(0, DK)
    cv = tl.arange(0, DV)

    q = _conv_silu_s(
        HIST, conv_row, conv_col, PROJ, proj_stride, CONV_W, kh * DK, rows, ck, KCONV
    )
    k = _conv_silu_s(
        HIST,
        conv_row,
        conv_col,
        PROJ,
        proj_stride,
        CONV_W,
        (HK + kh) * DK,
        rows,
        ck,
        KCONV,
    )
    v = _conv_silu_s(
        HIST,
        conv_row,
        conv_col,
        PROJ,
        proj_stride,
        CONV_W,
        2 * HK * DK + h * DV,
        rows,
        cv,
        KCONV,
    )
    q = q / tl.sqrt(tl.sum(q * q, axis=1) + 1e-6)[:, None] * scale
    k = k / tl.sqrt(tl.sum(k * k, axis=1) + 1e-6)[:, None]

    b = tl.load(PROJ + rows * proj_stride + B_OFF + h).to(tl.float32)
    a = tl.load(PROJ + rows * proj_stride + A_OFF + h).to(tl.float32)
    beta = tl.sigmoid(b)
    a_log = tl.load(A_LOG + h).to(tl.float32)
    dt_bias = tl.load(DT_BIAS + h).to(tl.float32)
    g = -tl.exp(a_log) * _softplus(a + dt_bias)
    gcum = tl.cumsum(g, axis=0)

    qb = q.to(tl.bfloat16)
    kb = k.to(tl.bfloat16)
    s_mat = tl.load(S0 + ck[:, None] * s_k + cv[None, :] * s_v).to(tl.bfloat16)
    q_s0 = tl.dot(qb, s_mat)
    k_s0 = tl.dot(kb, s_mat)

    kk = tl.dot(kb, tl.trans(kb))
    qk = tl.dot(qb, tl.trans(kb))
    ri = rows[:, None]
    rj = rows[None, :]
    ratio = tl.exp(tl.minimum(gcum[:, None] - gcum[None, :], 0.0))
    n_mat = tl.where(rj < ri, -(beta[:, None] * kk * ratio), 0.0)
    eye = tl.where(ri == rj, 1.0, 0.0)
    n2 = tl.dot(n_mat, n_mat, input_precision=SMALL_DOT)
    n4 = tl.dot(n2, n2, input_precision=SMALL_DOT)
    n8 = tl.dot(n4, n4, input_precision=SMALL_DOT)
    inv = tl.dot(eye + n_mat, eye + n2, input_precision=SMALL_DOT)
    inv = tl.dot(inv, eye + n4, input_precision=SMALL_DOT)
    inv = tl.dot(inv, eye + n8, input_precision=SMALL_DOT)
    decay = tl.exp(gcum)
    rhs = beta[:, None] * (v - decay[:, None] * k_s0)
    u = tl.dot(inv, rhs, input_precision=SMALL_DOT)
    m_mat = tl.where(rj <= ri, qk * ratio, 0.0)
    o = decay[:, None] * q_s0 + tl.dot(m_mat, u, input_precision=SMALL_DOT)

    z = tl.load(PROJ + rows[:, None] * proj_stride + Z_OFF + h * DV + cv[None, :])
    z = z.to(tl.float32)
    gate = _round_bf16(z * tl.sigmoid(z))
    rstd = 1.0 / tl.sqrt(tl.sum(o * o, axis=1) / DV + eps)
    w = tl.load(NORM_W + cv).to(tl.float32)
    y = o * rstd[:, None] * w[None, :] * gate
    tl.store(OUT + rows[:, None] * out_stride + h * DV + cv[None, :], y.to(tl.bfloat16))


def gdn_core_b(
    conv_pool: Tensor,
    proj: Tensor,
    conv_w: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    s_pool: Tensor,
    midx: Tensor,
    norm_w: Tensor,
    out: Tensor,
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    eps: float,
) -> Tensor:
    """Batched ``fast_kernels.gdn_core``: ``proj [B * 16, P]``; ``s_pool [slots,
    HV, V, K]`` fp32 and ``conv_pool [slots, conv_dim, K - 1]`` (one layer of
    SGLang's mamba pool), request b at slot ``midx[b]`` -> ``out [B * 16, HV * dv]``."""
    nb = midx.shape[0]
    hk, hv, dk, dv = num_k_heads, num_v_heads, head_k_dim, head_v_dim
    conv_dim = 2 * hk * dk + hv * dv
    kernel = conv_w.shape[1]
    if (
        (hk, hv, dk, dv, kernel) != (16, 32, 128, 128, 4)
        or proj.shape != (nb * BLOCK, conv_dim + hv * (dv + 2))
        or out.shape != (nb * BLOCK, hv * dv)
        or proj.stride(1) != 1
        or out.stride(1) != 1
        or conv_pool.shape[1:] != (conv_dim, kernel - 1)
        or s_pool.shape[1:] != (hv, dv, dk)
        or s_pool.dtype != torch.float32
    ):
        raise ValueError("Invalid Qwen3.5-4B batched GDN projection or state layout")
    _gdn_core_b_kernel[(hv, nb)](
        conv_pool,
        conv_pool.stride(0),
        conv_pool.stride(2),
        conv_pool.stride(1),
        proj,
        proj.stride(0),
        conv_w,
        a_log,
        dt_bias,
        s_pool,
        s_pool.stride(0),
        s_pool.stride(1),
        s_pool.stride(3),
        s_pool.stride(2),
        midx,
        norm_w,
        out,
        out.stride(0),
        eps,
        dk**-0.5,
        C=BLOCK,
        DK=dk,
        DV=dv,
        HK=hk,
        HV=hv,
        KCONV=kernel,
        Z_OFF=conv_dim,
        B_OFF=conv_dim + hv * dv,
        A_OFF=conv_dim + hv * dv + hv,
        SMALL_DOT="tf32",
        num_warps=4,
    )
    return out


# ------------------------------------------------------- A31 attention layer


@triton.jit
def _attn_prep_b_kernel(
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
    RIDX,
    VALID,
    eps,
    lag_eps,
    H: tl.constexpr,
    HKV: tl.constexpr,
    HLAG: tl.constexpr,
    D: tl.constexpr,
    ROT: tl.constexpr,
    C: tl.constexpr,
):
    """``sglang_gdn_kernels._attn_prep_paged_kernel`` for row ``b * C + i``:
    queries ``[B, H, C, D]``, the block's K/V into request b's verify rows (not
    for padding entries, ``VALID[b] == 0``), the lag query ``[B, HLAG, D]``."""
    grow = tl.program_id(0)
    head = tl.program_id(1)
    bq = grow // C
    row = grow % C
    T = tl.load(T_PTR + bq)
    loc = R2T + tl.load(RIDX + bq).to(tl.int64) * r2t_stride
    valid = tl.load(VALID + bq) != 0
    cols = tl.arange(0, D)
    pos = tl.load(POS + grow)
    k_off = H * 2 * D
    v_off = k_off + HKV * D
    lag_off = v_off + HKV * D
    base = QKV + grow * qkv_stride
    if head < H:
        y = _rope_norm(
            base + head * 2 * D, QN_W, eps, INV_FREQ, pos, cols, D, ROT, True, True
        )
        tl.store(Q_OUT + ((bq * H + head) * C + row) * D + cols, y.to(tl.bfloat16))
    elif head < H + HKV:
        if valid:
            kv = head - H
            y = _rope_norm(
                base + k_off + kv * D,
                KN_W,
                eps,
                INV_FREQ,
                pos,
                cols,
                D,
                ROT,
                True,
                True,
            )
            prow = tl.load(loc + T + row).to(tl.int64)
            dst = kv * cache_head_stride + prow * cache_row_stride + cols
            tl.store(K_CACHE + dst, y.to(tl.bfloat16))
    elif head < H + 2 * HKV:
        if valid:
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
            tl.store(LAG_OUT + (bq * HLAG + lag) * D + cols, y.to(tl.bfloat16))


@triton.jit
def _block_attn_b_kernel(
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
    sc_stride,
    CAND_V,
    CAND_I,
    T_PTR,
    R2T,
    r2t_stride,
    RIDX,
    CHUNK,
    NSPL,
    scale,
    G: tl.constexpr,
    C: tl.constexpr,
    D: tl.constexpr,
    BN: tl.constexpr,
    NSPLIT_MAX: tl.constexpr,
    TOPK: tl.constexpr,
    SUB: tl.constexpr,
):
    """``sglang_gdn_kernels._block_attn_paged_kernel`` for program (request,
    KV head, split) with the request's own chunk length / split count
    (``CHUNK[b]``, ``NSPL[b]``; splits past it exit). The pointer candidates of a
    split (top ``TOPK`` scores, ties to the lowest position) are selected over
    ``SUB``-key sub-blocks with a running top-k, which yields the batch-1
    candidate list exactly (a selection, no arithmetic)."""
    bq = tl.program_id(0)
    kvh = tl.program_id(1)
    split = tl.program_id(2)
    nspl = tl.load(NSPL + bq)
    if split >= nspl:
        return
    CH = tl.load(CHUNK + bq)
    T = tl.load(T_PTR + bq)
    loc = R2T + tl.load(RIDX + bq).to(tl.int64) * r2t_stride
    HKV = tl.num_programs(1)
    R: tl.constexpr = G * C
    rows = tl.arange(0, R)
    cols = tl.arange(0, D)
    q = tl.load(Q + ((bq * HKV + kvh) * R + rows)[:, None] * D + cols[None, :])
    lrow = tl.arange(0, 16)
    lag = tl.load(
        LAG + (bq * HKV + kvh) * D + lrow[:, None] * 0 + cols[None, :],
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
    sc_base = SCORES + (bq * HKV + kvh).to(tl.int64) * sc_stride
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
        tl.store(sc_base + keys, sc, mask=keys < start + CH)
    out = ((bq * HKV + kvh) * NSPLIT_MAX + split) * R + rows
    tl.store(PM + out, m)
    tl.store(PL + out, lsum)
    norm = tl.where(lsum > 0, 1.0 / lsum, 0.0)
    tl.store(
        PO + out[:, None] * D + cols[None, :], (acc * norm[:, None]).to(tl.bfloat16)
    )
    tl.debug_barrier()
    ks = tl.arange(0, TOPK)
    run_v = tl.full((TOPK,), float("-inf"), tl.float32)
    run_p = tl.full((TOPK,), 2147483647, tl.int32)
    for sb in tl.range(start, start + CH, SUB):
        pos = sb + tl.arange(0, SUB)
        sc = tl.load(sc_base + pos, mask=pos < end, other=float("-inf"))
        sc = tl.where(pos < T, sc, float("-inf"))
        new_v = tl.full((TOPK,), float("-inf"), tl.float32)
        new_p = tl.full((TOPK,), 2147483647, tl.int32)
        for i in tl.static_range(TOPK):
            best = tl.maximum(tl.max(run_v, axis=0), tl.max(sc, axis=0))
            at = tl.minimum(
                tl.min(tl.where(run_v == best, run_p, 2147483647), axis=0),
                tl.min(tl.where(sc == best, pos, 2147483647), axis=0),
            )
            new_v = tl.where(ks == i, best, new_v)
            new_p = tl.where(ks == i, at, new_p)
            run_v = tl.where((run_p == at) & (run_v == best), float("-inf"), run_v)
            sc = tl.where((pos == at) & (sc == best), float("-inf"), sc)
        run_v = new_v
        run_p = new_p
    cand = ((bq * HKV + kvh) * NSPLIT_MAX + split) * TOPK
    tl.store(CAND_V + cand + ks, run_v)
    tl.store(CAND_I + cand + ks, run_p)


@triton.jit
def _attn_out_b_kernel(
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
    RIDX,
    NSPL,
    D: tl.constexpr,
    G: tl.constexpr,
    C: tl.constexpr,
    NSPLIT: tl.constexpr,
    SPLITS: tl.constexpr,
    NSPLIT_MAX: tl.constexpr,
    TOPK: tl.constexpr,
    NCAND: tl.constexpr,
    HLAG: tl.constexpr,
    H: tl.constexpr,
):
    """``sglang_gdn_kernels._attn_out_paged_kernel`` for program (request, row,
    head) of the requests whose split count is ``NSPLIT`` (one launch per class;
    the combine's reduction width ``SPLITS`` is part of its order)."""
    bq = tl.program_id(0)
    row = tl.program_id(1)
    head = tl.program_id(2)
    if tl.load(NSPL + bq) != NSPLIT:
        return
    T = tl.load(T_PTR + bq)
    cols = tl.arange(0, D)
    grow = bq * C + row
    HKV: tl.constexpr = H // G
    if head < H:
        kvh = head // G
        r = (head % G) * C + row
        sp = tl.arange(0, SPLITS)
        live = sp < NSPLIT
        at_split = ((bq * HKV + kvh) * NSPLIT_MAX + sp) * (G * C) + r
        ms = tl.load(PM + at_split, mask=live, other=float("-inf"))
        ls = tl.load(PL + at_split, mask=live, other=0.0)
        top = tl.max(ms, axis=0)
        wts = tl.where(ls > 0, ls * tl.exp(ms - top), 0.0)
        part = tl.load(
            PO + at_split[:, None] * D + cols[None, :], mask=live[:, None], other=0.0
        )
        att = tl.sum(wts[:, None] * part.to(tl.float32), axis=0) / tl.sum(wts, axis=0)
        att = _round_bf16(att)
        g = tl.load(GATE + grow * gate_stride + head * 2 * D + D + cols).to(tl.float32)
        sig = _round_bf16(tl.sigmoid(g))
        tl.store(OUT + grow * out_stride + head * D + cols, (att * sig).to(tl.bfloat16))
    else:
        loc = R2T + tl.load(RIDX + bq).to(tl.int64) * r2t_stride
        lag = head - H
        ci = tl.arange(0, NCAND)
        have = ci < NSPLIT * TOPK
        cbase = (bq * HKV + lag) * NSPLIT_MAX * TOPK
        cand_v = tl.load(CAND_V + cbase + ci, mask=have, other=float("-inf"))
        cand_i = tl.load(CAND_I + cbase + ci, mask=have, other=2147483647)
        tops = tl.full((TOPK,), float("-inf"), tl.float32)
        ats = tl.zeros((TOPK,), dtype=tl.int32)
        ks = tl.arange(0, TOPK)
        for i in tl.static_range(TOPK):
            best = tl.max(cand_v, axis=0)
            at = tl.min(tl.where(cand_v == best, cand_i, 2147483647), axis=0)
            tops = tl.where(ks == i, best, tops)
            ats = tl.where(ks == i, at, ats)
            cand_v = tl.where((cand_i == at) & (cand_v == best), float("-inf"), cand_v)
        src = ats.to(tl.int64) + row
        ok = (src >= 0) & (src < T) & (tops > float("-inf"))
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
        tl.store(OUT + grow * out_stride + H * D + lag * D + cols, read.to(tl.bfloat16))


def attn_prep_b(
    qkv: Tensor,
    q_norm_w: Tensor,
    k_norm_w: Tensor,
    lag_norm_w: Tensor,
    inv_freq: Tensor,
    positions: Tensor,
    kv: PagedKV,
    t32: Tensor,
    ridx: Tensor,
    valid: Tensor,
    *,
    heads: int,
    kv_heads: int,
    lag_heads: int,
    head_dim: int,
    eps: float,
    lag_eps: float,
) -> tuple[Tensor, Tensor]:
    rows = qkv.shape[0]
    nb = rows // BLOCK
    q = torch.empty(nb, heads, BLOCK, head_dim, device=qkv.device, dtype=torch.bfloat16)
    lag = torch.empty(nb, lag_heads, head_dim, device=qkv.device, dtype=torch.bfloat16)
    _attn_prep_b_kernel[(rows, heads + 2 * kv_heads + lag_heads)](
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
        t32,
        kv.r2t,
        kv.r2t.stride(0),
        ridx,
        valid,
        eps,
        lag_eps,
        H=heads,
        HKV=kv_heads,
        HLAG=lag_heads,
        D=head_dim,
        ROT=2 * inv_freq.shape[0],
        C=BLOCK,
        num_warps=2,
    )
    return q, lag


def attention_pointer_b(
    q: Tensor,
    lag_q: Tensor,
    kv: PagedKV,
    t32: Tensor,
    ridx: Tensor,
    chunk: Tensor,
    nspl: Tensor,
    qkv: Tensor,
    *,
    topk: int,
    scale: float,
    nsplit_max: int,
    sc_stride: int,
    classes: tuple[int, ...],
) -> Tensor:
    """Batched ``sglang_gdn_kernels.paged_attention_pointer``: ``q [B, H, C, d]``,
    ``lag_q [B, Hlag, d]``; request b uses ``chunk[b]`` keys x ``nspl[b]``
    splits (its batch-1 bucket's ``pointer_split``; 0 splits = padding).
    ``classes``: the split counts that occur (one combine launch each);
    ``sc_stride`` covers the largest chunk * split count in the batch."""
    nb, heads, c, d = q.shape
    hkv = kv.k.shape[1]
    hlag = lag_q.shape[1]
    if (heads, hkv, hlag, d, topk) != (16, 4, 4, 256, 8):
        raise ValueError(
            "Expected 16 query, four KV and four lag heads, dimension 256, top-8"
        )
    g = heads // hkv
    dev = q.device
    pm = torch.empty(nb, hkv, nsplit_max, g * c, device=dev, dtype=torch.float32)
    pl = torch.empty(nb, hkv, nsplit_max, g * c, device=dev, dtype=torch.float32)
    po = torch.empty(nb, hkv, nsplit_max, g * c, d, device=dev, dtype=torch.bfloat16)
    scores = torch.empty(nb, hkv, sc_stride, device=dev, dtype=torch.float32)
    cand_v = torch.empty(nb, hkv, nsplit_max * topk, device=dev, dtype=torch.float32)
    cand_i = torch.empty(nb, hkv, nsplit_max * topk, device=dev, dtype=torch.int32)
    _block_attn_b_kernel[(nb, hkv, nsplit_max)](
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
        sc_stride,
        cand_v,
        cand_i,
        t32,
        kv.r2t,
        kv.r2t.stride(0),
        ridx,
        chunk,
        nspl,
        scale,
        G=g,
        C=c,
        D=d,
        BN=_ATTN_BN,
        NSPLIT_MAX=nsplit_max,
        TOPK=topk,
        SUB=128,
        num_warps=_ATTN_WARPS,
        num_stages=_ATTN_STAGES,
    )
    # Zero-split rows skip every combine. Don't feed uninitialized values
    # into the padded rows of the projection and the token-indexing head.
    out = torch.zeros(nb * c, (heads + hlag) * d, device=dev, dtype=torch.bfloat16)
    for ns in classes:
        _attn_out_b_kernel[(nb, c, heads + hlag)](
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
            t32,
            kv.r2t,
            kv.r2t.stride(0),
            ridx,
            nspl,
            D=d,
            G=g,
            C=c,
            NSPLIT=ns,
            SPLITS=triton.next_power_of_2(ns),
            NSPLIT_MAX=nsplit_max,
            TOPK=topk,
            NCAND=triton.next_power_of_2(ns * topk),
            HLAG=hlag,
            H=heads,
            num_warps=4,
        )
    return out


# ------------------------------------------------------ head-loop inputs


@triton.jit
def _ordered_key(val, ids):
    """``make_key`` of the head kernels (tag 0) as int64: fp32 bits mapped to a
    signed order, then the lower id first."""
    bits = val.to(tl.int32, bitcast=True)
    bits = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    return (bits.to(tl.int64) << 32) | (0xFFFFFF - ids).to(tl.int64)


@triton.jit
def _key_max_kernel(PKEY, OKEY, NCHUNK, BLOCK_N: tl.constexpr):
    grow = tl.program_id(0)
    i = tl.arange(0, BLOCK_N)
    k = tl.load(
        PKEY + grow.to(tl.int64) * NCHUNK + i,
        mask=i < NCHUNK,
        other=-9223372036854775807 - 1,
    )
    tl.store(OKEY + grow, tl.max(k, axis=0))


# ------------------------------------------------------ production-mode helpers


@triton.jit
def _glu_b_kernel(Y, y_stride, O, o_stride, I, BLOCK_N: tl.constexpr):  # noqa: E741
    """``silu(gate) * up`` of a stacked ``[gate | up]`` bf16 GEMM output, rounded
    as ``_linear_kernel``'s GLU epilogue rounds it."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    live = cols < I
    g = tl.load(Y + row * y_stride + cols, mask=live, other=0.0).to(tl.float32)
    u = tl.load(Y + row * y_stride + I + cols, mask=live, other=0.0).to(tl.float32)
    a = _round_bf16(g * tl.sigmoid(g))
    tl.store(O + row * o_stride + cols, (a * u).to(tl.bfloat16), mask=live)


def glu_b(y: Tensor) -> Tensor:
    """``[M, 2 I]`` (gate | up, bf16) -> ``silu(gate) * up`` ``[M, I]`` bf16."""
    m, n2 = y.shape
    i = n2 // 2
    out = torch.empty(m, i, device=y.device, dtype=torch.bfloat16)
    bn = 1024
    _glu_b_kernel[(m, triton.cdiv(i, bn))](
        y, y.stride(0), out, out.stride(0), i, BLOCK_N=bn, num_warps=4
    )
    return out


@triton.jit
def _lift_std_b_kernel(
    SRC, s_row, s_col, s_off, IDX, MX, SX, Z, z_stride, N, BLOCK_N: tl.constexpr
):
    """``Z[b, :N] = (SRC[IDX[b], :N] - MX) / SX`` (element ``n`` of row ``r`` at
    ``r * s_row + n * s_col + s_off``)."""
    b = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    live = cols < N
    r = tl.load(IDX + b).to(tl.int64)
    x = tl.load(
        SRC + r * s_row + cols.to(tl.int64) * s_col + s_off, mask=live, other=0.0
    ).to(tl.float32)
    mx = tl.load(MX + cols, mask=live, other=0.0)
    sx = tl.load(SX + cols, mask=live, other=1.0)
    z = tl.math.div_rn(x - mx, sx)
    tl.store(Z + b.to(tl.int64) * z_stride + cols, z.to(Z.dtype.element_ty), mask=live)


@triton.jit
def _lift_kv_b_kernel(
    T32,
    RIDX,
    R2T,
    r2t_stride,
    NROWS,
    KB,
    VB,
    kv_stride,
    COS,
    SIN,
    cs_stride,
    MX,
    SX,
    Z,
    z_stride,
    HKV: tl.constexpr,
    D: tl.constexpr,
    HALF: tl.constexpr,
):
    """KV head ``h`` of request ``b`` at position ``T - 1``: the key un-rotated
    (``sglang_gdn.unrope``: ``y1 c + y2 s``, ``y2 c - y1 s`` over the first
    ``2 HALF`` dims) and the value, standardized -> ``Z[b, h D + d]`` and
    ``Z[b, HKV D + h D + d]``."""
    b = tl.program_id(0)
    h = tl.program_id(1)
    t = tl.load(T32 + b)
    prev = tl.maximum(t - 1, 0)
    r = tl.load(RIDX + b).to(tl.int64)
    loc = tl.load(R2T + r * r2t_stride + prev).to(tl.int64)
    loc = tl.minimum(tl.maximum(loc, 0), NROWS - 1)
    d = tl.arange(0, D)
    lo = d < HALF
    rot = d < 2 * HALF
    partner = tl.where(lo, d + HALF, tl.where(rot, d - HALF, d))
    krow = KB + loc * kv_stride + h * D
    k = tl.load(krow + d).to(tl.float32)
    kp = tl.load(krow + partner).to(tl.float32)
    ci = tl.where(lo, d, d - HALF)
    c = tl.load(COS + b * cs_stride + ci, mask=rot, other=1.0)
    s = tl.load(SIN + b * cs_stride + ci, mask=rot, other=0.0)
    p1 = k * c
    p2 = kp * s
    key = tl.where(lo, p1 + p2, tl.where(rot, p1 - p2, k))
    v = tl.load(VB + loc * kv_stride + h * D + d).to(tl.float32)
    zrow = Z + b.to(tl.int64) * z_stride
    ck = h * D + d
    cv = HKV * D + h * D + d
    zk = tl.math.div_rn(key - tl.load(MX + ck), tl.load(SX + ck))
    zv = tl.math.div_rn(v - tl.load(MX + cv), tl.load(SX + cv))
    tl.store(zrow + ck, zk.to(Z.dtype.element_ty))
    tl.store(zrow + cv, zv.to(Z.dtype.element_ty))


def lift_inputs_b(
    anchor: Tensor,
    emb: Tensor,
    t32: Tensor,
    ridx: Tensor,
    r2t_flat: Tensor,
    r2t_w: int,
    kv_bufs: list[tuple[Tensor, Tensor]],
    cos: Tensor,
    sin: Tensor,
    conv_pools: list[Tensor],
    midx: Tensor,
    mx: Tensor,
    sx: Tensor,
    dtype: torch.dtype,
) -> Tensor:
    """The lift's standardized inputs ``z [B, F]`` for B requests in 1 + KV
    layers + conv layers launches: the anchor embedding, per KV layer the
    un-rotated key and the value at ``T - 1`` (from the paged pool through
    ``req_to_token``), per conv layer the last conv-state column (mamba pool at
    ``midx``). Matches the batch-one gather (same fp32
    operations: ``cos`` / ``sin`` precomputed by torch, no FMA contraction, IEEE
    division)."""
    nb = anchor.shape[0]
    total = (
        emb.shape[1]
        + sum(2 * k.shape[1] * k.shape[2] for k, _ in kv_bufs)
        + sum(cp.shape[1] for cp in conv_pools)
    )
    if mx.shape != (total,) or sx.shape != (total,):
        raise ValueError(
            "Lift statistics do not match embedding, KV and convolution widths"
        )
    z = torch.empty(nb, total, device=anchor.device, dtype=dtype)
    bn = 1024
    off = 0
    n = emb.shape[1]
    _lift_std_b_kernel[(nb, triton.cdiv(n, bn))](
        emb,
        emb.stride(0),
        emb.stride(1),
        0,
        anchor,
        mx,
        sx,
        z,
        z.stride(0),
        n,
        BLOCK_N=bn,
        num_warps=4,
        enable_fp_fusion=False,
    )
    off += n
    for kbuf, vbuf in kv_bufs:
        rows, hkv, d = kbuf.shape
        if (
            kbuf.stride()[1:] != (d, 1)
            or vbuf.stride() != kbuf.stride()
            or vbuf.shape != kbuf.shape
        ):
            raise ValueError("Expected matching K/V buffers with contiguous head rows")
        _lift_kv_b_kernel[(nb, hkv)](
            t32,
            ridx,
            r2t_flat,
            r2t_w,
            rows,
            kbuf,
            vbuf,
            kbuf.stride(0),
            cos,
            sin,
            cos.stride(0),
            mx[off:],
            sx[off:],
            z[:, off:],
            z.stride(0),
            HKV=hkv,
            D=d,
            HALF=cos.shape[1],
            num_warps=4,
            enable_fp_fusion=False,
        )
        off += 2 * hkv * d
    for cp in conv_pools:
        n = cp.shape[1]
        _lift_std_b_kernel[(nb, triton.cdiv(n, bn))](
            cp,
            cp.stride(0),
            cp.stride(1),
            (cp.shape[2] - 1) * cp.stride(2),
            midx,
            mx[off:],
            sx[off:],
            z[:, off:],
            z.stride(0),
            n,
            BLOCK_N=bn,
            num_warps=4,
            enable_fp_fusion=False,
        )
        off += n
    return z


@triton.jit
def _head_prep_sorted_kernel(
    LOGITS,
    l_stride,
    INSIDE,
    PREFIX,
    BASE,
    PKEY,
    N,
    V,
    NCHUNK,
    CHUNKV: tl.constexpr,
):
    """Program (slot row, vocabulary chunk), one coalesced pass over the chunk:
    the best outside-subset key, and the subset logits written to their rows of
    an id-sorted subset (row = ``PREFIX[chunk]`` + rank of the token among the
    chunk's subset tokens)."""
    grow = tl.program_id(0)
    part = tl.program_id(1)
    lrow = LOGITS + grow.to(tl.int64) * l_stride
    v = part * CHUNKV + tl.arange(0, CHUNKV)
    live = v < V
    ins = tl.load(INSIDE + v, mask=live, other=0) != 0
    lg_raw = tl.load(lrow + v, mask=live, other=0.0)
    out = live & (ins == 0)
    key = _ordered_key(tl.where(out, lg_raw.to(tl.float32), 0.0), v)
    key = tl.where(out, key, -9223372036854775807 - 1)
    tl.store(PKEY + grow.to(tl.int64) * NCHUNK + part, tl.max(key, axis=0))
    pos = tl.load(PREFIX + part) + tl.cumsum(ins.to(tl.int32), axis=0) - 1
    tl.store(BASE + grow.to(tl.int64) * N + pos, lg_raw, mask=ins)


def head_prep_sorted(
    logits: Tensor,
    inside: Tensor,
    prefix: Tensor,
    n: int,
    base: Tensor,
    okey: Tensor,
    chunkv: int = 4096,
) -> None:
    """Gather an id-sorted subset and outside maxima in one pass over the logits:
    ``inside [V]`` (uint8, 1 = in the subset), ``prefix [chunks]`` (subset tokens
    below each chunk's first id); same outputs (``base`` rows in sorted order)."""
    rows, v = logits.shape
    nchunk = triton.cdiv(v, chunkv)
    if (
        prefix.shape != (nchunk,)
        or inside.shape != (v,)
        or base.numel() != rows * n
        or okey.numel() != rows
        or not base.is_contiguous()
        or not okey.is_contiguous()
    ):
        raise ValueError("Invalid sorted subset or head workspace layout")
    pkey = torch.empty(rows, nchunk, device=logits.device, dtype=torch.int64)
    _head_prep_sorted_kernel[(rows, nchunk)](
        logits,
        logits.stride(0),
        inside,
        prefix,
        base,
        pkey,
        n,
        v,
        nchunk,
        CHUNKV=chunkv,
        num_warps=8,
    )
    _key_max_kernel[(rows,)](pkey, okey, nchunk, BLOCK_N=triton.next_power_of_2(nchunk))
