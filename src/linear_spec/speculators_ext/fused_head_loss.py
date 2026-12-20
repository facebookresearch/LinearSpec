# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Original V3 chunked head and CE with gradients computed in the forward.

The paper training backend selects this CUDA implementation for 2B and 9B.
The optional close-call KL branch is inactive for the released recipes.
``paper_ce_v2._ChunkedLinearCE`` forms each ``[rows, vocab]`` chunk of logits twice (forward, and again
in backward) and, for ckl, the target's distribution twice; its backward falls back to eager fp32
sweeps whenever a head pointer's boost needs a gradient (every ``*_ptr_*`` arm). Here the D-PACE weights
are known per chunk (a chunk holds whole blocks, and the weights depend only on the block's own CE), so
the forward computes each chunk's loss gradient right away, as Liger's fused linear CE does:

- one GEMM for the logits, one Triton pass for the softmax statistics (low-rank bias and pointer boost
  applied in-register, rounded to bf16 as the eager adds round them), and one Triton pass that writes the
  bf16 logit gradient (CE and close-call KL) and the boost gradient;
- the target's distribution is formed once per chunk, for the chunk's distinct target positions only, as
  bf16 logits plus a per-row log-sum-exp (never an fp32 ``[rows, vocab]`` table);
- the head's bf16 weight is cast once per call (autocast recast the fp32 frozen weight on every GEMM).

Backward only scales the stored gradients by the incoming scalar. The loss is the same expression as
``compound_loss`` with the D-PACE decay of the CE confidence (``_close_kl_metrics`` /
``compute_metrics_from_hidden``); gradients agree to fp32 rounding (online vs two-pass log-sum-exp).
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl
from speculators.losses import dpace_loss_decay
from speculators.losses.utils import _LOSS_REDUCTION_EPS
from torch import Tensor

_BLOCK = 2048


@triton.jit
def _logit_block(
    raw_ptr,
    low_ptr,
    offs,
    cmask,
    bid,
    bval,
    HAS_LOW: tl.constexpr,
    HAS_BOOST: tl.constexpr,
):
    z = tl.load(raw_ptr + offs, mask=cmask, other=0.0).to(tl.float32)
    if HAS_LOW:
        lw = tl.load(low_ptr + offs, mask=cmask, other=0.0).to(tl.float32)
        z = (z + lw).to(tl.bfloat16).to(tl.float32)
    if HAS_BOOST:
        z = tl.where(offs == bid, (z + bval).to(tl.bfloat16).to(tl.float32), z)
    return z


@triton.jit
def _stats_kernel(
    raw_ptr,
    low_ptr,
    bid_ptr,
    bval_ptr,
    ids_ptr,
    lse_ptr,
    picked_ptr,
    pred_ptr,
    n_cols,
    HAS_LOW: tl.constexpr,
    HAS_BOOST: tl.constexpr,
    HAS_IDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Per row: log-sum-exp, the logit at ``ids`` and the argmax (first on ties) of the bf16 logits."""
    row = tl.program_id(0).to(tl.int64)
    raw_ptr += row * n_cols
    low_ptr += row * n_cols
    bid = -1
    bval = 0.0
    if HAS_BOOST:
        bid = tl.load(bid_ptr + row).to(tl.int64)
        bval = tl.load(bval_ptr + row).to(tl.float32)
    m = tl.full([BLOCK], float("-inf"), tl.float32)
    s = tl.zeros([BLOCK], tl.float32)
    best = tl.full([BLOCK], float("-inf"), tl.float32)
    best_i = tl.zeros([BLOCK], tl.int64)
    for start in range(0, n_cols, BLOCK):
        offs = start + tl.arange(0, BLOCK).to(tl.int64)
        cmask = offs < n_cols
        z = _logit_block(raw_ptr, low_ptr, offs, cmask, bid, bval, HAS_LOW, HAS_BOOST)
        z = tl.where(cmask, z, float("-inf"))
        m_new = tl.maximum(m, z)
        # lanes that have seen only padding keep m = -inf (exp(-inf - -inf) would be NaN)
        alpha = tl.where(m_new == float("-inf"), 0.0, tl.exp(m - m_new))
        s = s * alpha + tl.where(cmask, tl.exp(z - m_new), 0.0)
        m = m_new
        up = z > best
        best_i = tl.where(up, offs, best_i)
        best = tl.where(up, z, best)
    mx = tl.max(m, 0)
    tot = tl.sum(s * tl.exp(m - mx), 0)
    tl.store(lse_ptr + row, mx + tl.log(tot))
    bmax = tl.max(best, 0)
    big = 1 << 62
    tl.store(pred_ptr + row, tl.min(tl.where(best == bmax, best_i, big), 0))
    if HAS_IDS:
        idx = tl.load(ids_ptr + row).to(tl.int64)
        z1 = _logit_block(
            raw_ptr, low_ptr, idx, idx < n_cols, bid, bval, HAS_LOW, HAS_BOOST
        )
        tl.store(picked_ptr + row, z1)


@triton.jit
def _grad_kernel(
    raw_ptr,
    low_ptr,
    bid_ptr,
    bval_ptr,
    ids_ptr,
    lse_ptr,
    gce_ptr,
    t_ptr,
    tinv_ptr,
    tlse_ptr,
    gkl_ptr,
    grad_ptr,
    gboost_ptr,
    kl_ptr,
    n_cols,
    HAS_LOW: tl.constexpr,
    HAS_BOOST: tl.constexpr,
    HAS_T: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Per row: d loss / d logits = g_ce (q - onehot(id)) + g_kl (q - p), written in bf16; the boost
    gradient (fp32, at the boosted token); the KL sum p (log p - log q) (rows with g_kl > 0 or all).
    """
    row = tl.program_id(0).to(tl.int64)
    raw_ptr += row * n_cols
    low_ptr += row * n_cols
    grad_ptr += row * n_cols
    bid = -1
    bval = 0.0
    if HAS_BOOST:
        bid = tl.load(bid_ptr + row).to(tl.int64)
        bval = tl.load(bval_ptr + row).to(tl.float32)
    lse = tl.load(lse_ptr + row)
    gce = tl.load(gce_ptr + row)
    idx = tl.load(ids_ptr + row).to(tl.int64)
    gkl = 0.0
    tlse = 0.0
    if HAS_T:
        gkl = tl.load(gkl_ptr + row)
        trow = tl.load(tinv_ptr + row).to(tl.int64)
        t_ptr += trow * n_cols
        tlse = tl.load(tlse_ptr + trow)
    klv = tl.zeros([BLOCK], tl.float32)
    gb = tl.zeros([BLOCK], tl.float32)
    for start in range(0, n_cols, BLOCK):
        offs = start + tl.arange(0, BLOCK).to(tl.int64)
        cmask = offs < n_cols
        z = _logit_block(raw_ptr, low_ptr, offs, cmask, bid, bval, HAS_LOW, HAS_BOOST)
        logq = z - lse
        q = tl.exp(logq)
        g = q * gce - tl.where(offs == idx, gce, 0.0)
        if HAS_T:
            logp = tl.load(t_ptr + offs, mask=cmask, other=0.0).to(tl.float32) - tlse
            p = tl.exp(logp)
            g = g + (q - p) * gkl
            klv += tl.where(cmask & (p > 0), p * (logp - logq), 0.0)
        if HAS_BOOST:
            gb += tl.where(offs == bid, g, 0.0)
        tl.store(grad_ptr + offs, g.to(tl.bfloat16), mask=cmask)
    if HAS_BOOST:
        tl.store(gboost_ptr + row, tl.sum(gb, 0))
    if HAS_T:
        tl.store(kl_ptr + row, tl.sum(klv, 0))


def _row_stats(
    raw: Tensor,
    low: Tensor | None,
    bid: Tensor | None,
    bval: Tensor | None,
    ids: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor]:
    n, v = raw.shape
    lse = torch.empty(n, device=raw.device, dtype=torch.float32)
    picked = torch.empty(n, device=raw.device, dtype=torch.float32)
    pred = torch.empty(n, device=raw.device, dtype=torch.long)
    dummy = raw
    _stats_kernel[(n,)](
        raw,
        low if low is not None else dummy,
        bid if bid is not None else dummy,
        bval if bval is not None else dummy,
        ids if ids is not None else dummy,
        lse,
        picked,
        pred,
        v,
        HAS_LOW=low is not None,
        HAS_BOOST=bid is not None,
        HAS_IDS=ids is not None,
        BLOCK=_BLOCK,
        num_warps=8,
    )
    return lse, picked, pred


class _FusedHeadLoss(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        hidden: Tensor,
        low: Tensor | None,
        low_weight: Tensor | None,
        boost_value: Tensor | None,
        weight: Tensor,
        ids: Tensor,
        mask: Tensor,
        boost_ids: Tensor | None,
        target_table: Tensor | None,
        target_index: Tensor | None,
        rows: int,
        block_size: int,
        dpace_alpha: float,
        threshold: float,
        out: dict,
    ) -> Tensor:
        n, dev = hidden.shape[0], hidden.device
        bf = torch.bfloat16
        w = weight.detach().to(bf)
        lw = None if low_weight is None else low_weight.detach().to(bf)
        has_t = target_table is not None
        ce = torch.empty(n, device=dev, dtype=torch.float32)
        pred = torch.empty(n, device=dev, dtype=torch.long)
        kl = torch.zeros(n, device=dev, dtype=torch.float32)
        top1 = torch.zeros(n, device=dev, dtype=torch.float32)
        weights = torch.empty(n, device=dev, dtype=torch.float32)
        close = torch.zeros(n, device=dev, dtype=torch.float32)
        need_h = ctx.needs_input_grad[0]
        need_l = low is not None and ctx.needs_input_grad[1]
        need_lw = low_weight is not None and ctx.needs_input_grad[2]
        need_b = boost_value is not None and ctx.needs_input_grad[3]
        grad_h = torch.empty_like(hidden) if need_h else None
        grad_l = torch.empty_like(low) if need_l else None
        grad_lw = (
            torch.zeros(low_weight.shape, device=dev, dtype=torch.float32)
            if need_lw
            else None
        )
        grad_b = (
            torch.zeros(n, device=dev, dtype=torch.float32)
            if boost_value is not None
            else None
        )
        maskf = mask.to(torch.float32)
        denom = maskf.sum() + _LOSS_REDUCTION_EPS
        for start in range(0, n, rows):
            part = slice(start, start + rows)
            h = hidden[part].to(bf)
            raw = h @ w.t()
            lowp = z = None
            if low is not None:
                z = low[part].to(bf)
                lowp = z @ lw.t()
            bid = None if boost_ids is None else boost_ids[part]
            bval = None if boost_value is None else boost_value[part].to(bf).float()
            lse, picked, pred[part] = _row_stats(raw, lowp, bid, bval, ids[part])
            ce[part] = lse - picked
            mrow = maskf[part]
            wt = dpace_loss_decay(
                None,
                mrow[None],
                block_size,
                dpace_alpha,
                elementwise_loss=(ce[part] * mrow)[None],
            )[0]
            weights[part] = wt
            g_mixed = mrow * wt / denom
            t = tinv = tlse = gkl = None
            if has_t:
                unique, tinv = torch.unique(target_index[part], return_inverse=True)
                t = target_table[unique].to(bf) @ w.t()
                tlse, _, _ = _row_stats(t, None, None, None, None)
                tmax = t.amax(-1).float()
                top1_rows = torch.exp(tmax - tlse).index_select(0, tinv)
                top1[part] = top1_rows
                cl = (top1_rows < threshold).to(torch.float32) * mrow
                close[part] = cl
                gkl = g_mixed * cl
                g_ce = g_mixed * (1.0 - cl)
            else:
                g_ce = g_mixed
            grad = torch.empty_like(raw)
            dummy = raw
            gb_part = grad_b[part] if grad_b is not None else dummy
            kl_part = kl[part]
            _grad_kernel[(raw.shape[0],)](
                raw,
                lowp if lowp is not None else dummy,
                bid if bid is not None else dummy,
                bval if bval is not None else dummy,
                ids[part],
                lse,
                g_ce.contiguous(),
                t if has_t else dummy,
                tinv if has_t else dummy,
                tlse if has_t else dummy,
                gkl.contiguous() if has_t else dummy,
                grad,
                gb_part,
                kl_part,
                raw.shape[1],
                HAS_LOW=lowp is not None,
                HAS_BOOST=bid is not None,
                HAS_T=has_t,
                BLOCK=_BLOCK,
                num_warps=8,
            )
            del raw, lowp, t
            if grad_h is not None:
                grad_h[part] = grad @ w
            if grad_l is not None:
                grad_l[part] = grad @ lw
            if grad_lw is not None:
                grad_lw += (grad.t() @ z).float()
            del grad
        mixed = ce * (1.0 - close) + kl * close
        loss = (mixed * maskf * weights).sum() / denom
        ctx.save_for_backward(grad_h, grad_l, grad_lw, grad_b)
        ctx.dtypes = (
            None if low_weight is None else low_weight.dtype,
            None if boost_value is None else boost_value.dtype,
        )
        ctx.need_b = need_b
        out.update(ce=ce, pred=pred, kl=kl, top1=top1, close=close)
        return loss

    @staticmethod
    def backward(ctx: Any, grad_loss: Tensor) -> tuple:  # type: ignore[override]
        grad_h, grad_l, grad_lw, grad_b = ctx.saved_tensors
        lw_dtype, b_dtype = ctx.dtypes
        one = bool((grad_loss == 1).item()) if grad_loss.numel() == 1 else False

        def scale(t: Tensor | None) -> Tensor | None:
            if t is None or one:
                return t
            return (t.float() * grad_loss).to(t.dtype)

        gh, gl = scale(grad_h), scale(grad_l)
        glw = None if grad_lw is None else scale(grad_lw).to(lw_dtype)
        gb = None if (grad_b is None or not ctx.need_b) else scale(grad_b).to(b_dtype)
        return (gh, gl, glw, gb) + (None,) * 11


@torch.compiler.disable
def fused_head_loss(
    hidden: Tensor,
    head: torch.nn.Linear,
    target_ids: Tensor,
    loss_mask: Tensor,
    block_size: int,
    dpace_alpha: float,
    rows: int,
    low: Tensor | None = None,
    low_head: torch.nn.Linear | None = None,
    boost: tuple[Tensor, Tensor] | None = None,
    target_rows: Any = None,
    close_threshold: float = 0.0,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None, Tensor | None]:
    """``(loss, ce, pred, kl, top1)``: the D-PACE weighted CE (with ``close_threshold`` > 0 and
    ``target_rows``, the forward KL on close calls in its place) of ``head(hidden)`` (+ ``low_head(low)``,
    then ``boost``) against ``target_ids``; ``ce``, ``pred``, ``kl``, ``top1`` are ``[1, T]`` and detached.
    """
    if rows % block_size:
        raise ValueError("the fused head loss needs chunks of whole blocks")
    shape = target_ids.shape
    flat = hidden.reshape(-1, hidden.shape[-1])
    ids = target_ids.reshape(-1).contiguous()
    flat_low = None if low is None else low.reshape(-1, low.shape[-1])
    boost_ids = boost_value = None
    if boost is not None:
        boost_ids = boost[0].reshape(-1).contiguous()
        boost_value = boost[1].reshape(-1)
    table = index = None
    if close_threshold > 0:
        if isinstance(target_rows, tuple):
            table, index = target_rows
            table = table.reshape(-1, table.shape[-1]).detach()
            index = index.reshape(-1).contiguous()
        else:
            table = target_rows.reshape(-1, target_rows.shape[-1]).detach()
            index = torch.arange(table.shape[0], device=table.device)
    out: dict = {}
    loss = _FusedHeadLoss.apply(
        flat,
        flat_low,
        None if low_head is None else low_head.weight,
        boost_value,
        head.weight,
        ids,
        loss_mask.reshape(-1),
        boost_ids,
        table,
        index,
        rows,
        block_size,
        dpace_alpha,
        close_threshold,
        out,
    )
    kl = out["kl"].view(shape) if table is not None else None
    top1 = out["top1"].view(shape) if table is not None else None
    return loss, out["ce"].view(shape), out["pred"].view(shape), kl, top1
