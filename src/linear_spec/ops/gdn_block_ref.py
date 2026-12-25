# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Pure-torch reference operators for LinearSpec GDN draft blocks.

The state ``S`` is ``[d_k, d_v]`` (key -> value); each step first decays ``S`` by
``exp(g_t)``, then writes the effective value ``u_t = beta_t (v_t - S^T k_t)``
as ``S += k_t u_t^T``; outputs read ``o_t = S_t^T q_t``. ``q``/``k`` must already
be L2-normalized (and ``q`` scaled) by the caller.

Block operators take arbitrary leading batch dims: ``q, k: [..., C, d_k]``,
``v: [..., C, d_v]``, ``beta, g: [..., C]``, ``s0: [..., d_k, d_v]``. A block
touches ``S0`` only through the reads ``q S0`` and ``k S0`` (``[..., C, d_v]``);
the ``*_reads`` variants take those instead of ``S0`` and return outputs only,
so a caller can apply a state projection to the reads without forming the
projected state.
Varlen helpers take packed token-major tensors (``[T, H, ...]``) with
``cu_seqlens`` document boundaries, like fla's varlen kernels.

These are readable references for tests, not fast kernels.
"""

from __future__ import annotations

import torch
from torch import Tensor


def decay_matrix(g: Tensor) -> tuple[Tensor, Tensor]:
    """Return ``(G, Gamma)``: ``G = cumsum(g)`` over the block and
    ``Gamma[i, j] = exp(G_i - G_j)`` for ``j <= i`` (zero above the diagonal)."""
    cum = torch.cumsum(g, dim=-1)
    size = g.shape[-1]
    lower = torch.ones(size, size, dtype=torch.bool, device=g.device).tril()
    diff = (cum[..., :, None] - cum[..., None, :]).masked_fill(~lower, 0.0)
    return cum, torch.where(lower, torch.exp(diff), torch.zeros_like(diff))


def effective_writes(
    k: Tensor, v: Tensor, beta: Tensor, g: Tensor, s0: Tensor
) -> Tensor:
    """Effective values ``u`` of a block via one lower-triangular solve:
    ``(I + diag(beta) tril(K K^T * Gamma, -1)) u = beta (V - exp(G) (K S0))``."""
    cum, gamma = decay_matrix(g)
    return _writes(k, v, beta, cum, gamma, k @ s0)


def _writes(
    k: Tensor, v: Tensor, beta: Tensor, cum: Tensor, gamma: Tensor, k_s0: Tensor
) -> Tensor:
    size = k.shape[-2]
    eye = torch.eye(size, dtype=k.dtype, device=k.device)
    system = eye + beta[..., :, None] * torch.tril((k @ k.mT) * gamma, diagonal=-1)
    rhs = beta[..., :, None] * (v - torch.exp(cum)[..., :, None] * k_s0)
    return torch.linalg.solve_triangular(system, rhs, upper=False)


def state_after(k: Tensor, u: Tensor, cum: Tensor, s0: Tensor, t: int) -> Tensor:
    """State after block token ``t``:
    ``exp(G_t) S0 + sum_{j<=t} exp(G_t - G_j) k_j u_j^T``."""
    decay = torch.exp(cum[..., t : t + 1] - cum[..., : t + 1])
    carried = torch.exp(cum[..., t])[..., None, None] * s0
    return carried + (k[..., : t + 1, :] * decay[..., :, None]).mT @ u[..., : t + 1, :]


def causal_block(
    q: Tensor, k: Tensor, v: Tensor, beta: Tensor, g: Tensor, s0: Tensor
) -> tuple[Tensor, Tensor]:
    """Exact sequential gated delta rule over one block, in closed form.
    Returns ``(outputs [..., C, d_v], end state [..., d_k, d_v])``."""
    cum, gamma = decay_matrix(g)
    u = effective_writes(k, v, beta, g, s0)
    out = torch.exp(cum)[..., :, None] * (q @ s0) + ((q @ k.mT) * gamma) @ u
    return out, state_after(k, u, cum, s0, k.shape[-2] - 1)


def causal_block_reads(
    q: Tensor, k: Tensor, v: Tensor, beta: Tensor, g: Tensor, q_s0: Tensor, k_s0: Tensor
) -> Tensor:
    """``causal_block`` outputs from the reads ``q_s0 = q S0``, ``k_s0 = k S0``."""
    cum, gamma = decay_matrix(g)
    u = _writes(k, v, beta, cum, gamma, k_s0)
    return torch.exp(cum)[..., :, None] * q_s0 + ((q @ k.mT) * gamma) @ u


def _group_anchors(anchors: list[int]) -> dict[int, list[int]]:
    wanted: dict[int, list[int]] = {}
    for idx, pos in enumerate(anchors):
        wanted.setdefault(pos, []).append(idx)
    return wanted


def _doc_anchor_states(
    k: Tensor,
    v: Tensor,
    beta: Tensor,
    g: Tensor,
    wanted: dict[int, list[int]],
    chunk_size: int,
) -> dict[int, Tensor]:
    """States before every wanted position inside one document
    (``k, v, beta, g`` hold only that document, head-major ``[H, T, ...]``)."""
    heads, length = k.shape[0], k.shape[1]
    state = torch.zeros(heads, k.shape[2], v.shape[2], dtype=k.dtype, device=k.device)
    found: dict[int, Tensor] = {0: state} if 0 in wanted else {}
    for c in range(0, length, chunk_size):
        stop = min(c + chunk_size, length)
        kc, vc, bc, gc = k[:, c:stop], v[:, c:stop], beta[:, c:stop], g[:, c:stop]
        cum = torch.cumsum(gc, dim=-1)
        u = effective_writes(kc, vc, bc, gc, state)
        for a in range(c + 1, min(stop + 1, length)):
            if a in wanted:
                found[a] = state_after(kc, u, cum, state, a - 1 - c)
        state = state_after(kc, u, cum, state, stop - 1 - c)
    return found


def anchor_states(
    k: Tensor,
    v: Tensor,
    beta: Tensor,
    g: Tensor,
    cu_seqlens: list[int],
    anchors: list[int],
    chunk_size: int = 64,
) -> Tensor:
    """States just before each anchor token (after tokens ``< a`` of its document).

    Packed inputs: ``k [T, H, d_k]``, ``v [T, H, d_v]``, ``beta, g [T, H]``.
    Documents are ``[cu_seqlens[i], cu_seqlens[i+1])``; the state resets to zero
    at each document start and chunks never cross documents (fla varlen
    semantics). Inside a chunk starting at ``c`` with start state ``h_c``:
    ``S_{a-1} = exp(G_t) h_c + sum_{j<=t} exp(G_t - G_j) k_j u_j^T``,
    ``t = a - 1 - c``, ``G`` = chunk-local cumulative log-decay.
    Returns ``[len(anchors), H, d_k, d_v]`` in the order of ``anchors``.
    """
    heads, dk, dv = k.shape[1], k.shape[2], v.shape[2]
    out = torch.zeros(len(anchors), heads, dk, dv, dtype=k.dtype, device=k.device)
    wanted = _group_anchors(anchors)
    for start, end in zip(cu_seqlens[:-1], cu_seqlens[1:]):
        local = {
            pos - start: idxs for pos, idxs in wanted.items() if start <= pos < end
        }
        if not local:
            continue
        found = _doc_anchor_states(
            k[start:end].transpose(0, 1),
            v[start:end].transpose(0, 1),
            beta[start:end].transpose(0, 1),
            g[start:end].transpose(0, 1),
            local,
            chunk_size,
        )
        for pos, idxs in local.items():
            out[idxs] = found[pos]
    return out


def conv_history(
    u: Tensor, cu_seqlens: list[int], anchors: list[int], width: int = 4
) -> Tensor:
    """The ``width - 1`` pre-conv rows before each anchor (oldest first), zeroed
    where they would cross the start of the anchor's document.
    ``u: [T, D]`` -> ``[len(anchors), width - 1, D]``."""
    lags = width - 1
    out = torch.zeros(len(anchors), lags, u.shape[-1], dtype=u.dtype, device=u.device)
    for idx, a in enumerate(anchors):
        doc_start = max(s for s in cu_seqlens[:-1] if s <= a)
        for lag in range(lags):
            pos = a - lags + lag
            if pos >= doc_start:
                out[idx, lag] = u[pos]
    return out
