# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Fused GDN recurrence, split-K projections, norms and rotary embedding."""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra import libdevice


@triton.jit
def _softplus(x):
    # torch.nn.functional.softplus (beta 1, threshold 20)
    return tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))


@triton.jit
def _round_bf16(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _conv_silu(
    HIST,
    hist_stride,
    PROJ,
    proj_stride,
    CONV_W,
    col0,
    rows,
    cols,
    KCONV: tl.constexpr,
):
    """Depthwise causal conv of columns ``col0 + cols`` over [history (KCONV - 1
    rows); block] for the block rows ``rows``, then SiLU, rounded to bf16 as
    the module rounds it -> fp32 ``[rows, cols]``. The window is loaded once;
    each tap's row shift is a 0/1 selection matmul (exact)."""
    C: tl.constexpr = rows.shape[0]
    WR: tl.constexpr = 2 * C  # >= C + KCONV - 1 window rows
    wr = tl.arange(0, WR)
    hist_row = wr < KCONV - 1
    own_row = (wr >= KCONV - 1) & (wr < KCONV - 1 + C)
    window = tl.load(
        HIST + wr[:, None] * hist_stride + col0 + cols[None, :],
        mask=hist_row[:, None],
        other=0.0,
    ) + tl.load(
        PROJ + (wr - (KCONV - 1))[:, None] * proj_stride + col0 + cols[None, :],
        mask=own_row[:, None],
        other=0.0,
    )
    acc = tl.zeros((C, cols.shape[0]), dtype=tl.float32)
    for j in tl.static_range(KCONV):
        # output row t, tap j reads window row t + j (time t - (KCONV - 1) + j)
        select = tl.where(wr[None, :] == rows[:, None] + j, 1.0, 0.0).to(window.dtype)
        w = tl.load(CONV_W + (col0 + cols) * KCONV + j).to(tl.float32)
        acc += tl.dot(select, window) * w[None, :]
    return _round_bf16(acc * tl.sigmoid(acc))


@triton.jit
def _gdn_core_kernel(
    HIST,
    hist_stride,
    PROJ,
    proj_stride,
    CONV_W,
    A_LOG,
    DT_BIAS,
    S0,
    PA,
    PB,
    PGAMMA,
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
    PROJECT: tl.constexpr,
    SMALL_DOT: tl.constexpr,
):
    """Program h: value head h's outputs for the block (its key head's q/k)."""
    h = tl.program_id(0)
    kh = h // (HV // HK)
    rows = tl.arange(0, C)
    ck = tl.arange(0, DK)
    cv = tl.arange(0, DV)

    q = _conv_silu(
        HIST, hist_stride, PROJ, proj_stride, CONV_W, kh * DK, rows, ck, KCONV
    )
    k = _conv_silu(
        HIST, hist_stride, PROJ, proj_stride, CONV_W, (HK + kh) * DK, rows, ck, KCONV
    )
    v = _conv_silu(
        HIST,
        hist_stride,
        PROJ,
        proj_stride,
        CONV_W,
        2 * HK * DK + h * DV,
        rows,
        cv,
        KCONV,
    )
    # fla's L2 norm (eps inside the square root); q also gets dk**-0.5
    q = q / tl.sqrt(tl.sum(q * q, axis=1) + 1e-6)[:, None] * scale
    k = k / tl.sqrt(tl.sum(k * k, axis=1) + 1e-6)[:, None]

    b = tl.load(PROJ + rows * proj_stride + B_OFF + h).to(tl.float32)
    a = tl.load(PROJ + rows * proj_stride + A_OFF + h).to(tl.float32)
    beta = tl.sigmoid(b)
    a_log = tl.load(A_LOG + h).to(tl.float32)
    dt_bias = tl.load(DT_BIAS + h).to(tl.float32)
    g = -tl.exp(a_log) * _softplus(a + dt_bias)
    gcum = tl.cumsum(g, axis=0)  # log decay from the block start through each row

    qb = q.to(tl.bfloat16)
    kb = k.to(tl.bfloat16)
    # Reads of the initial state, q S0 and k S0 ([C, DV]), with bf16 operands
    # and fp32 accumulation (as fla's chunk kernels read the state).
    if PROJECT:  # S0 = gamma * A S B (StateProjection), read as ((x A) S) B
        a_mat = tl.load(PA + kh * DK * DK + ck[:, None] * DK + ck[None, :])
        qa = tl.dot(qb, a_mat).to(tl.bfloat16)
        ka = tl.dot(kb, a_mat).to(tl.bfloat16)
        s_mat = tl.load(S0 + h * DK * DV + ck[:, None] * DV + cv[None, :]).to(
            tl.bfloat16
        )
        qs = tl.dot(qa, s_mat).to(tl.bfloat16)
        ks = tl.dot(ka, s_mat).to(tl.bfloat16)
        b_mat = tl.load(PB + h * DV * DV + cv[:, None] * DV + cv[None, :])
        gamma = tl.load(PGAMMA + h).to(tl.float32)
        q_s0 = tl.dot(qs, b_mat) * gamma
        k_s0 = tl.dot(ks, b_mat) * gamma
    else:
        s_mat = tl.load(S0 + h * DK * DV + ck[:, None] * DV + cv[None, :]).to(
            tl.bfloat16
        )
        q_s0 = tl.dot(qb, s_mat)
        k_s0 = tl.dot(kb, s_mat)

    # One chunk of the gated delta rule (WY form): with G_i = exp(gcum_i),
    # (I + A) U = diag(beta) (V - diag(G) K S0), A_ij = beta_i (G_i / G_j) k_i.k_j
    # for j < i; O = diag(G) Q S0 + (QK^T o G_i / G_j, j <= i) U.
    kk = tl.dot(kb, tl.trans(kb))
    qk = tl.dot(qb, tl.trans(kb))
    ri = rows[:, None]
    rj = rows[None, :]
    ratio = tl.exp(tl.minimum(gcum[:, None] - gcum[None, :], 0.0))
    n_mat = tl.where(rj < ri, -(beta[:, None] * kk * ratio), 0.0)  # -A
    eye = tl.where(ri == rj, 1.0, 0.0)
    # (I + A)^-1 = (I - A)(I + A^2)(I + A^4)(I + A^8): A is nilpotent (16 x 16)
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

    # Gated RMS norm over the head: norm(o) * w * silu(z) (silu rounded to bf16
    # as F.silu on the module's bf16 z).
    z = tl.load(PROJ + rows[:, None] * proj_stride + Z_OFF + h * DV + cv[None, :])
    z = z.to(tl.float32)
    gate = _round_bf16(z * tl.sigmoid(z))
    rstd = 1.0 / tl.sqrt(tl.sum(o * o, axis=1) / DV + eps)
    w = tl.load(NORM_W + cv).to(tl.float32)
    y = o * rstd[:, None] * w[None, :] * gate
    tl.store(OUT + rows[:, None] * out_stride + h * DV + cv[None, :], y.to(tl.bfloat16))


# gdn_core launch: the 16 x 16 products of the block solve in TF32 (as close
# to fp32 math as fla's chunk kernels), 4 warps, one program per value head.
_SMALL_DOT = "tf32"
_WARPS = 4


def gdn_core(
    hist: Tensor,
    proj: Tensor,
    conv_w: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    state: Tensor,
    norm_w: Tensor,
    out: Tensor,
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    eps: float,
    projection: tuple[Tensor, Tensor, Tensor] | None = None,
) -> Tensor:
    """One draft GDN block at batch 1 -> ``out [C, Hv * dv]`` (bf16), the input
    of ``out_proj``.

    ``proj [C, P]``: the block rows of the packed projection ``[q k v | z | b |
    a]`` (any row stride); ``hist [kernel - 1, conv_dim]``: the pre-conv rows
    before the block; ``conv_w [conv_dim, kernel]``; ``state [Hv, dk_t, dv_t]``
    fp32, used as the initial state, or with ``projection = (a [Hk, dk, dk_t],
    b [Hv, dv_t, dv], gamma [Hv])`` through ``gamma * a S b``."""
    c = proj.shape[0]
    hk, hv, dk, dv = num_k_heads, num_v_heads, head_k_dim, head_v_dim
    conv_dim = 2 * hk * dk + hv * dv
    kernel = conv_w.shape[1]
    assert proj.stride(1) == 1 and hist.stride(1) == 1 and out.stride(1) == 1
    assert hist.shape[0] == kernel - 1 and conv_w.shape[0] == conv_dim
    assert c == 16 and dk == dv, "one 16-row block with dk == dv"
    pa, pb, pg = projection if projection is not None else (state, state, state)
    _gdn_core_kernel[(hv,)](
        hist,
        hist.stride(0),
        proj,
        proj.stride(0),
        conv_w,
        a_log,
        dt_bias,
        state,
        pa,
        pb,
        pg,
        norm_w,
        out,
        out.stride(0),
        eps,
        dk**-0.5,
        C=c,
        DK=dk,
        DV=dv,
        HK=hk,
        HV=hv,
        KCONV=kernel,
        Z_OFF=conv_dim,
        B_OFF=conv_dim + hv * dv,
        A_OFF=conv_dim + hv * dv + hv,
        PROJECT=projection is not None,
        SMALL_DOT=_SMALL_DOT,
        num_warps=_WARPS,
    )
    return out


# ------------------------------------------------------------- skinny GEMMs


@triton.jit
def _linear_kernel(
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
    """``Y = X W^T`` for a few rows of ``X``: programs over (column block,
    K slice). ``SPLIT > 1``: fp32 partial products ``[SPLIT, M, N]`` (the
    consumer sums them). ``GLU``: ``W`` stacks gate and up rows (``UP`` apart);
    ``Y = silu(X Wg^T) * (X Wu^T)`` rounded as the modules round it.
    ``ARGMAX``: also each row's first maximum of its bf16 outputs in this
    column block -> ``PV, PI [M, column blocks]``."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    rows = tl.arange(0, BM)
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
        if GLU:  # bf16 gate / up GEMM outputs, F.silu on bf16, bf16 product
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
            nblk = tl.num_programs(0)
            tl.store(PV + rows * nblk + pid_n, best, mask=rows < M)
            tl.store(PI + rows * nblk + pid_n, at, mask=rows < M)
    else:
        tl.store(Y + (pid_k * M + rows[:, None]) * N + cols[None, :], acc, mask=mask)


# (BN, BK, SPLIT, warps, stages) by (kind, N, K): the best of a sweep on an
# A100 at M = 16 with cold weights (Qwen3.5-4B shapes); else defaults.
_LINEAR_CONFIGS: dict[tuple[str, int, int], tuple[int, int, int, int, int]] = {
    ("wide", 12352, 2560): (64, 64, 1, 4, 4),  # GDN q/k/v/z/b/a
    ("wide", 11264, 2560): (64, 64, 1, 4, 4),  # attention q/gate, k, v, lag_q
    ("glu", 9216, 2560): (32, 128, 1, 4, 3),  # MLP gate/up + SiLU
    ("split", 2560, 4096): (64, 128, 2, 4, 3),  # GDN out_proj
    ("split", 2560, 9216): (64, 256, 2, 4, 3),  # MLP down_proj
    ("split", 2560, 5120): (64, 128, 2, 4, 3),  # attention o_proj + lag_o
    ("wide", 248320, 2560): (256, 128, 1, 4, 3),  # LM head
    ("wide", 12352, 4096): (64, 64, 1, 4, 4),  # GDN q/k/v/z/b/a
    ("wide", 11264, 4096): (64, 64, 1, 4, 4),  # attention q/gate, k, v, lag_q
    ("glu", 12288, 4096): (64, 128, 1, 4, 3),  # MLP gate/up + SiLU (both)
    ("split", 4096, 4096): (128, 128, 2, 4, 3),  # GDN out_proj; DFlash o_proj
    ("split", 4096, 12288): (128, 128, 2, 8, 3),  # MLP down_proj (both)
    ("split", 4096, 5120): (128, 128, 2, 8, 3),  # attention o_proj + lag_o
    ("wide", 248320, 4096): (128, 256, 1, 4, 2),  # LM head (both)
}
_DEFAULT_WIDE = (64, 128, 1, 4, 3)
_DEFAULT_SPLIT = (64, 128, 2, 4, 3)


def _linear_config(kind: str, n: int, k: int) -> tuple[int, int, int, int, int]:
    cfg = _LINEAR_CONFIGS.get((kind, n, k))
    if cfg is not None:
        return cfg
    if kind == "split":
        return _DEFAULT_SPLIT
    return _DEFAULT_WIDE


def linear(
    x: Tensor,
    weight: Tensor,
    *,
    glu: bool = False,
    split: bool = False,
    config: Any = None,
) -> Tensor:
    """``x [M, K] @ weight[N, K]^T`` for small M (bf16). ``glu``: ``weight``
    stacks [gate; up] (``[2 I, K]``) -> ``silu(gate) * up`` ``[M, I]`` bf16.
    ``split``: fp32 partials ``[S, M, N]`` over K slices (summed by
    ``rms_norm``), for narrow outputs with long K."""
    m, k = x.shape
    n = weight.shape[0] // 2 if glu else weight.shape[0]
    kind = "glu" if glu else ("split" if split else "wide")
    bn, bk, nsplit, warps, stages = config or _linear_config(kind, n, k)
    if not split:
        nsplit = 1
    assert k % (nsplit * bk) == 0 and x.stride(1) == 1 and weight.stride(1) == 1
    bm = 16 if m <= 16 else 32
    assert m <= bm
    if split:
        y = torch.empty(nsplit, m, n, device=x.device, dtype=torch.float32)
    else:
        y = torch.empty(m, n, device=x.device, dtype=torch.bfloat16)
    _linear_kernel[(triton.cdiv(n, bn), nsplit)](
        x,
        x.stride(0),
        weight,
        weight.stride(0),
        y,
        y.stride(-2),
        m,
        n,
        KSPLIT=k // nsplit,
        BM=bm,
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


def linear_argmax(
    x: Tensor, weight: Tensor, vocab: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """``logits = x @ weight^T`` (bf16) and each row's argmax (first maximum
    of the bf16 logits), mapped through ``vocab`` (token ids of the weight's
    rows) if given -> ``(logits [M, N], ids [M] int64)``."""
    m, k = x.shape
    n = weight.shape[0]
    bn, bk, _, warps, stages = _linear_config("wide", n, k)
    assert k % bk == 0 and x.stride(1) == 1 and weight.stride(1) == 1
    bm = 16 if m <= 16 else 32
    assert m <= bm
    nblk = triton.cdiv(n, bn)
    y = torch.empty(m, n, device=x.device, dtype=torch.bfloat16)
    pv = torch.empty(m, nblk, device=x.device, dtype=torch.float32)
    pi = torch.empty(m, nblk, device=x.device, dtype=torch.int32)
    _linear_kernel[(nblk, 1)](
        x,
        x.stride(0),
        weight,
        weight.stride(0),
        y,
        y.stride(0),
        m,
        n,
        KSPLIT=k,
        BM=bm,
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
    _argmax_final_kernel[(m,)](
        pv,
        pi,
        ids,
        vocab if vocab is not None else ids,
        NB=nblk,
        BLOCK=triton.next_power_of_2(nblk),
        HAS_VOCAB=vocab is not None,
    )
    return y, ids


# ------------------------------------------------------------------ RMS norms


@triton.jit
def _rms_norm_kernel(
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
    BLOCK: tl.constexpr,
    NSPLIT: tl.constexpr,
    HAS_RES: tl.constexpr,
    OFFSET: tl.constexpr,
    ROUND_FIRST: tl.constexpr,
    SHIFT: tl.constexpr,
):
    row = tl.program_id(0)
    src = tl.maximum(row - SHIFT, 0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    x = tl.load(X + src * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
    if NSPLIT > 1:  # split-K partials of a GEMM, whose output the modules round
        for s in tl.static_range(1, NSPLIT):
            x += tl.load(
                X + s * split_stride + src * x_stride + cols, mask=mask, other=0.0
            )
        x = _round_bf16(x)
    if HAS_RES:
        # the residual stream is bf16: the sum is rounded as the modules round it
        r = tl.load(R + src * r_stride + cols, mask=mask, other=0.0).to(tl.float32)
        x = _round_bf16(x + r)
        tl.store(RES_OUT + row * res_stride + cols, x.to(tl.bfloat16), mask=mask)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / D + eps)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    if OFFSET:
        w = w + 1.0
    y = x * rstd
    if ROUND_FIRST:  # Qwen3RMSNorm: weight * normed.to(bf16)
        y = _round_bf16(y)
    tl.store(Y + row * y_stride + cols, (y * w).to(tl.bfloat16), mask=mask)


def rms_norm(
    x: Tensor,
    weight: Tensor,
    eps: float,
    *,
    offset: bool = False,
    round_first: bool = False,
    residual: Tensor | None = None,
    res_out: Tensor | None = None,
    out: Tensor | None = None,
    shift: int = 0,
) -> Any:
    """Row-wise RMS norm of ``x [M, D]`` (any dtype; or ``[S, M, D]`` fp32
    split-K partials of ``linear(..., split=True)``, summed and rounded to
    bf16) -> bf16 ``[M, D]``. ``offset``: weight ``1 + w`` (Qwen3.5 / Gemma);
    ``round_first``: the normed rows are rounded to bf16 before the weight
    (Qwen3RMSNorm). With ``residual``, ``x + residual`` (rounded to bf16) is
    normed and the result is ``(normed, sum)``. ``shift``: output row ``i``
    norms input row ``max(i - shift, 0)``."""
    nsplit = x.shape[0] if x.dim() == 3 else 1
    m, d = x.shape[-2:]
    if out is None:
        out = torch.empty(m, d, device=x.device, dtype=torch.bfloat16)
    has_res = residual is not None
    if has_res and res_out is None:
        res_out = torch.empty(m, d, device=x.device, dtype=torch.bfloat16)
    r = residual if has_res else x
    ro = res_out if has_res else out
    _rms_norm_kernel[(m,)](
        x,
        x.stride(-2),
        x.stride(0) if nsplit > 1 else 0,
        r,
        r.stride(0),
        ro,
        ro.stride(0),
        weight,
        out,
        out.stride(0),
        eps,
        D=d,
        BLOCK=triton.next_power_of_2(d),
        NSPLIT=nsplit,
        HAS_RES=has_res,
        OFFSET=offset,
        ROUND_FIRST=round_first,
        SHIFT=shift,
        num_warps=8,
    )
    return (out, res_out) if has_res else out


@triton.jit
def _rope_norm(
    SRC,
    W,
    eps,
    INV_FREQ,
    pos,
    cols,
    D: tl.constexpr,
    ROT: tl.constexpr,
    OFFSET: tl.constexpr,
    BF16_STEPS: tl.constexpr,
):
    """RMS-normed head vector ``SRC[cols]`` (weight ``w`` or ``1 + w``) with
    partial RoPE (rotate_half over the first ``ROT`` dims) at ``pos``, cos/sin
    rounded to bf16 as the rotary module returns them. ``BF16_STEPS``: every
    step rounded to bf16 as the q/k path's bf16 ops round them (q_norm output,
    each product and the sum of ``apply_rotary_pos_emb``); else fp32 math (the
    copy pointer's query: ``nn.RMSNorm`` runs in fp32 under autocast)."""
    half: tl.constexpr = ROT // 2
    x = tl.load(SRC + cols).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / D + eps)
    w = tl.load(W + cols).to(tl.float32)
    rot = cols < ROT
    partner = tl.where(cols < half, cols + half, cols - half)
    partner = tl.where(rot, partner, cols)
    xp = tl.load(SRC + partner).to(tl.float32)
    wp = tl.load(W + partner).to(tl.float32)
    if OFFSET:
        w = w + 1.0
        wp = wp + 1.0
    y = x * rstd * w
    yp = xp * rstd * wp
    if BF16_STEPS:
        y = _round_bf16(y)
        yp = _round_bf16(yp)
    freq = pos.to(tl.float32) * tl.load(INV_FREQ + (cols % half), mask=rot, other=0.0)
    cos = _round_bf16(libdevice.cos(freq))
    sin = _round_bf16(libdevice.sin(freq))
    rotated = tl.where(cols < half, -yp, yp)
    if BF16_STEPS:
        out = _round_bf16(_round_bf16(y * cos) + _round_bf16(rotated * sin))
    else:
        out = y * cos + rotated * sin
    return tl.where(rot, out, y)


# attention_pointer launch (A100 sweep at d = 256, 64 packed query rows)
_ATTN_BN = 32
_ATTN_WARPS = 4
_ATTN_STAGES = 2


# ------------------------------------------------------------------ argmax


@triton.jit
def _argmax_final_kernel(
    PV, PI, OUT, VOCAB, NB: tl.constexpr, BLOCK: tl.constexpr, HAS_VOCAB: tl.constexpr
):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    v = tl.load(PV + row * NB + i, mask=i < NB, other=float("-inf"))
    at = tl.load(PI + row * NB + i, mask=i < NB, other=2147483647)
    best = tl.max(v, axis=0)
    idx = tl.min(tl.where(v == best, at, 2147483647), axis=0)
    if HAS_VOCAB:
        tl.store(OUT + row, tl.load(VOCAB + idx).to(tl.int64))
    else:
        tl.store(OUT + row, idx.to(tl.int64))
