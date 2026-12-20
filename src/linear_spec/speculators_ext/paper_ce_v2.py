# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Original 4B chunked projection and autograd function.

The pointer path compiles the row statistics but computes boost gradients
in FP32 in backward. Import this module only when selecting the V2 loss.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

_FUSED_CE = True


def _fwd_stats(logits: Tensor, ids: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    work = logits.float()
    lse = torch.logsumexp(work, dim=-1)
    picked = work.gather(-1, ids[:, None]).squeeze(-1)
    return lse, picked, logits.argmax(-1)


def _fwd_kl(logits: Tensor, lse: Tensor, p: Tensor) -> Tensor:
    log_q = logits.float() - lse[:, None]
    return (torch.special.xlogy(p, p) - p * log_q).sum(-1)


def _bwd_grad(
    logits: Tensor, lse: Tensor, g: Tensor, ids: Tensor, extra: Tensor | None
) -> Tensor:
    q = (logits.float() - lse[:, None]).exp()
    p = q * g[:, None]
    hit = torch.arange(p.shape[1], device=p.device)[None, :] == ids[:, None]
    p = p - torch.where(hit, g[:, None], 0.0)
    if extra is not None:
        p = p + extra
    return p.to(logits.dtype)


def _bwd_kl_extra(logits: Tensor, lse: Tensor, target: Tensor, gtv: Tensor) -> Tensor:
    q = (logits.float() - lse[:, None]).exp()
    return (q - target) * gtv[:, None]


if _FUSED_CE:
    _fwd_stats_c = torch.compile(_fwd_stats, dynamic=False)
    _fwd_kl_c = torch.compile(_fwd_kl, dynamic=False)
    _bwd_grad_c = torch.compile(_bwd_grad, dynamic=False)
    _bwd_kl_extra_c = torch.compile(_bwd_kl_extra, dynamic=False)


def _unique_rows(index: Tensor) -> tuple[Tensor, Tensor]:
    """The distinct table rows a chunk reads, and each row's slot among them."""
    return torch.unique(index, return_inverse=True)


class _ChunkedLinearCE(torch.autograd.Function):
    """Per-row CE of ``hidden @ weight.T (+ bias) (+ low @ low_weight.T)`` against
    ``ids``, ``rows`` rows at a time: a ``[rows, vocab]`` chunk of logits exists at
    once, and backward recomputes it, so the ``[N·C, vocab]`` logits are never
    materialized. Also returns each row's argmax (for the metrics). Logits are
    formed as the head's forward forms them (under the same autocast), and the CE is
    taken in fp32. ``boost_ids, boost`` (``[n]`` each) add ``boost`` to each row's
    logit of token ``boost_ids`` after the low-rank bias: a head pointer's.

    With ``target_rows [n, H]`` (the target's normed last hidden at each row's
    position) and ``target_weight`` (its head), also returns each row's TV
    distance ``1 - sum(min(q, p))`` between the drafter's softmax ``q`` and the
    target's ``p = softmax(target_rows @ target_weight.T)``, differentiable in the
    drafter's logits (``p`` is a constant); backward recomputes both chunks.
    ``divergence="kl"`` returns the forward KL ``sum p (log p - log q)`` instead.
    The fourth output is each row's target top-1 probability ``max p`` (zeros
    without target rows; not differentiable)."""

    @staticmethod
    def _logits(
        h: Tensor,
        weight: Tensor,
        bias: Tensor | None,
        low: Tensor | None,
        low_weight: Tensor | None,
        boost_ids: Tensor | None = None,
        boost: Tensor | None = None,
    ) -> Tensor:
        logits = torch.nn.functional.linear(h, weight, bias)
        if low is not None:
            # As the stock path adds a Markov head's bias: ``logits + bias.to(logits.dtype)``.
            logits = logits + torch.nn.functional.linear(low, low_weight).to(
                logits.dtype
            )
        if boost is not None:
            assert boost_ids is not None
            logits = logits.scatter_add(
                1, boost_ids[:, None], boost[:, None].to(logits.dtype)
            )
        return logits

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(  # type: ignore[override]
        ctx: Any,
        hidden: Tensor,
        weight: Tensor,
        bias: Tensor | None,
        low: Tensor | None,
        low_weight: Tensor | None,
        ids: Tensor,
        rows: int,
        boost_ids: Tensor | None = None,
        boost: Tensor | None = None,
        target_rows: Tensor | None = None,
        target_weight: Tensor | None = None,
        divergence: str = "tv",
        target_index: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if divergence not in ("tv", "kl"):
            raise ValueError(f"unknown divergence {divergence!r}")
        n = hidden.shape[0]
        lse = torch.empty(n, device=hidden.device, dtype=torch.float32)
        picked = torch.empty(n, device=hidden.device, dtype=torch.float32)
        pred = torch.empty(n, device=hidden.device, dtype=torch.long)
        tv = torch.zeros(n, device=hidden.device, dtype=torch.float32)
        top1 = torch.zeros(n, device=hidden.device, dtype=torch.float32)
        for start in range(0, n, rows):
            part = slice(start, start + rows)
            logits = _ChunkedLinearCE._logits(
                hidden[part],
                weight,
                bias,
                None if low is None else low[part],
                low_weight,
                None if boost_ids is None else boost_ids[part],
                None if boost is None else boost[part],
            )
            if _FUSED_CE and hidden.is_cuda:
                lse[part], picked[part], pred[part] = _fwd_stats_c(logits, ids[part])
                work = None
            else:
                work = logits.float()
                lse[part] = torch.logsumexp(work, dim=-1)
                picked[part] = work.gather(-1, ids[part, None]).squeeze(-1)
                pred[part] = logits.argmax(-1)
            if target_rows is not None:
                p = _ChunkedLinearCE._chunk_target(
                    target_rows, target_weight, target_index, part
                )
                top1[part] = p.amax(-1)
                if _FUSED_CE and hidden.is_cuda and divergence == "kl":
                    tv[part] = _fwd_kl_c(logits, lse[part], p)
                elif divergence == "kl":
                    if work is None:
                        work = logits.float()
                    log_q = work - lse[part, None]
                    tv[part] = (torch.special.xlogy(p, p) - p * log_q).sum(-1)
                    del log_q
                else:
                    if work is None:
                        work = logits.float()
                    q = (work - lse[part, None]).exp_()
                    tv[part] = 1.0 - torch.minimum(q, p).sum(-1)
                    del q
                del p
            del logits, work
        ctx.save_for_backward(
            hidden,
            weight,
            bias,
            low,
            low_weight,
            ids,
            lse,
            boost_ids,
            boost,
            target_rows,
            target_weight,
            target_index,
        )
        ctx.rows = rows
        ctx.divergence = divergence
        ctx.mark_non_differentiable(pred, top1)
        return lse - picked, pred, tv, top1

    @staticmethod
    def _target_probs(rows: Tensor, weight: Tensor) -> Tensor:
        """The target's distribution (fp32) at ``rows`` (normed last hidden)."""
        logits = torch.nn.functional.linear(rows, weight)
        return torch.softmax(logits.float(), dim=-1)

    @staticmethod
    def _chunk_target(
        table: Tensor, weight: Tensor, index: Tensor | None, part: slice
    ) -> Tensor:
        """The target distribution of a chunk's rows: ``table[part]``'s, or with
        ``index`` (LINEAR_SPEC_DEDUP_TARGET), the head over the chunk's distinct
        table rows only, gathered back to its rows."""
        if index is None:
            return _ChunkedLinearCE._target_probs(table[part], weight)
        unique, inverse = _unique_rows(index[part])
        return _ChunkedLinearCE._target_probs(table[unique], weight).index_select(
            0, inverse
        )

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(  # type: ignore[override]
        ctx: Any,
        grad: Tensor | None,
        _grad_pred: Tensor | None,
        grad_tv: Tensor | None,
        _grad_top1: Tensor | None = None,
    ) -> tuple:
        (
            hidden,
            weight,
            bias,
            low,
            low_weight,
            ids,
            lse,
            boost_ids,
            boost,
            target_rows,
            target_weight,
            target_index,
        ) = ctx.saved_tensors
        if grad is None:
            grad = torch.zeros_like(lse)
        if target_rows is None:
            grad_tv = None
        need_h, need_w, need_b, need_l, need_lw = ctx.needs_input_grad[:5]
        need_boost = ctx.needs_input_grad[8]

        def zeros(t: Tensor | None, need: bool) -> Tensor | None:
            if not need or t is None:
                return None
            return torch.zeros(t.shape, device=t.device, dtype=torch.float32)

        grad_h = torch.empty_like(hidden) if need_h else None
        grad_l = torch.empty_like(low) if need_l and low is not None else None
        grad_w, grad_b, grad_lw = (
            zeros(weight, need_w),
            zeros(bias, need_b),
            zeros(low_weight, need_lw),
        )
        grad_boost = zeros(boost, need_boost)
        for start in range(0, hidden.shape[0], ctx.rows):
            part = slice(start, start + ctx.rows)
            h = hidden[part]
            z = None if low is None else low[part]
            bi = None if boost_ids is None else boost_ids[part]
            logits = _ChunkedLinearCE._logits(
                h,
                weight,
                bias,
                z,
                low_weight,
                bi,
                None if boost is None else boost[part],
            )
            g = grad[part].float()
            if (
                _FUSED_CE
                and hidden.is_cuda
                and grad_boost is None
                and (grad_tv is None or ctx.divergence == "kl")
            ):
                extra = None
                if grad_tv is not None:
                    target = _ChunkedLinearCE._chunk_target(
                        target_rows, target_weight, target_index, part
                    )
                    extra = _bwd_kl_extra_c(
                        logits, lse[part], target, grad_tv[part].float()
                    )
                    del target
                p = _bwd_grad_c(logits, lse[part], g, ids[part], extra)
                del extra, logits
                if grad_h is not None:
                    grad_h[part] = p @ weight.to(p.dtype)
                if grad_w is not None:
                    grad_w += (p.t() @ h.to(p.dtype)).float()
                if grad_b is not None:
                    grad_b += p.float().sum(0)
                if grad_l is not None:
                    grad_l[part] = p @ low_weight.to(p.dtype)
                if grad_lw is not None:
                    grad_lw += (p.t() @ z.to(p.dtype)).float()
                del p
                continue
            q = (logits.float() - lse[part, None]).exp_()
            if grad_tv is not None and ctx.divergence == "kl":
                # d KL(p || q) / d z = q - p.
                target = _ChunkedLinearCE._chunk_target(
                    target_rows, target_weight, target_index, part
                )
                tv_grad = (q - target) * grad_tv[part].float()[:, None]
                del target
            elif grad_tv is not None:
                # d TV / d z_i = q_i (Q_A - [i in A]), A = {v : q_v < p_v}.
                target = _ChunkedLinearCE._chunk_target(
                    target_rows, target_weight, target_index, part
                )
                below = (q < target).float()
                del target
                mass = (q * below).sum(-1, keepdim=True)
                tv_grad = q * (mass - below) * grad_tv[part].float()[:, None]
                del below
            p = q.mul_(g[:, None])
            p.scatter_add_(1, ids[part, None], -g[:, None])
            if grad_tv is not None:
                p.add_(tv_grad)
                del tv_grad
            if grad_boost is not None:
                grad_boost[part] = p.gather(1, bi[:, None]).squeeze(1)
            p = p.to(logits.dtype)
            del logits
            if grad_h is not None:
                grad_h[part] = p @ weight.to(p.dtype)
            if grad_w is not None:
                grad_w += (p.t() @ h.to(p.dtype)).float()
            if grad_b is not None:
                grad_b += p.float().sum(0)
            if grad_l is not None:
                grad_l[part] = p @ low_weight.to(p.dtype)
            if grad_lw is not None:
                grad_lw += (p.t() @ z.to(p.dtype)).float()
            del p
        return (
            grad_h,
            None if grad_w is None else grad_w.to(weight.dtype),
            None if grad_b is None else grad_b.to(bias.dtype),
            grad_l,
            None if grad_lw is None else grad_lw.to(low_weight.dtype),
            None,
            None,
            None,
            None if grad_boost is None else grad_boost.to(boost.dtype),
            None,
            None,
            None,
            None,
        )


@torch.compiler.disable
def chunked_linear_ce(
    hidden: Tensor,
    head: torch.nn.Linear,
    target_ids: Tensor,
    rows: int,
    low: Tensor | None = None,
    low_head: torch.nn.Linear | None = None,
    boost: tuple[Tensor, Tensor] | None = None,
    target_rows: Tensor | None = None,
    divergence: str = "tv",
    with_top1: bool = False,
) -> tuple[Tensor, ...]:
    """``(ce, pred, tv)`` ``[1, T]`` of ``head(hidden)`` (``hidden [1, T, H]``) against
    ``target_ids [1, T]``, without materializing the ``[T, vocab]`` logits. With
    ``low [1, T, r]`` and a bias-free ``low_head`` (``r -> vocab``), the logits are
    ``head(hidden) + low_head(low)``: a low-rank logit bias such as a Markov head's,
    formed chunk by chunk with the head's. ``boost = (ids, value)`` (``[1, T]``
    each) then adds ``value`` to each row's logit of token ``ids`` (a head
    pointer's successor). With ``target_rows [1, T, H]`` (the target's normed
    last hidden at each row's position), ``tv`` is each row's TV distance to the
    target's distribution under the same head (``_ChunkedLinearCE``); else None.
    ``divergence="kl"``: the forward KL from the target's distribution instead of
    TV. ``with_top1`` appends each row's target top-1 probability ``[1, T]``.

    Runs eagerly: Inductor fuses the chunks' logit gathers into one kernel whose
    indices overflow past 2**31 elements (an illegal memory access at 248K vocab x
    16K rows, torch 2.13), and would keep the chunks' logits alive anyway."""
    if (low is None) != (low_head is None):
        raise ValueError("low and low_head go together")
    if low_head is not None and low_head.bias is not None:
        raise ValueError("low_head must not have a bias")
    flat = hidden.reshape(-1, hidden.shape[-1])
    ids = target_ids.reshape(-1).contiguous()
    flat_low = None if low is None else low.reshape(-1, low.shape[-1])
    boost_ids = boost_value = None
    if boost is not None:
        boost_ids = boost[0].reshape(-1).contiguous()
        boost_value = boost[1].reshape(-1)
    flat_target = target_index = None
    if isinstance(target_rows, tuple):  # (table [1, T, H], row index [1, n])
        target_rows, index = target_rows
        target_index = index.reshape(-1).contiguous()
    if target_rows is not None:
        flat_target = target_rows.reshape(-1, target_rows.shape[-1]).detach()
    ce, pred, tv, top1 = _ChunkedLinearCE.apply(
        flat,
        head.weight,
        head.bias,
        flat_low,
        None if low_head is None else low_head.weight,
        ids,
        rows,
        boost_ids,
        boost_value,
        flat_target,
        None if flat_target is None else head.weight.detach(),
        divergence,
        target_index,
    )
    shape = target_ids.shape
    out = (
        ce.view(shape),
        pred.view(shape),
        None if flat_target is None else tv.view(shape),
    )
    return (*out, top1.view(shape)) if with_top1 else out
