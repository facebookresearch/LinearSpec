# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Per-anchor target GDN states and conv history from captured layer inputs.

``x`` holds the captured inputs of target GDN layer ``m`` (Speculators id
``m``: the pre-norm residual stream), packed ``[T, hidden]`` with
``cu_seqlens``. For each anchor ``a`` this returns the layer's recurrent state
after the tokens ``< a`` of its document and its conv history (pre-conv rows
``a - 3 .. a - 1``): what a draft block starting at ``a`` is conditioned on.

``anchor_bundle`` is the readable reference. ``anchor_bundle_fast`` gives the
same result with one chunk scan per document plus one batched closed form over
all anchors: with ``t = a - 1`` in chunk ``c`` (first token ``c0``),
``S(a) = exp(G_t) h_c + sum_{c0 <= j <= t} exp(G_t - G_j) k_j u_j^T``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from ..ops import gdn_block_ref as ref
from .qwen35_gdn import gdn_inputs, GDNInputs, GDNWeights


@dataclass(frozen=True)
class AnchorBundle:
    states: Tensor  # [N, Hv, dk, dv]
    conv_history: Tensor  # [N, conv_kernel - 1, conv_dim]


@dataclass(frozen=True)
class ChunkScan:
    """Chunk-level quantities of one layer over packed documents."""

    start_state: Tensor  # [NC, Hv, dk, dv] state at each chunk start
    writes: Tensor  # [T, Hv, dv] effective writes u_t
    cum: Tensor  # [T, Hv] chunk-local cumulative log-decay G_t
    chunk_of: Tensor  # [T] chunk index of each token
    chunk_first: Tensor  # [NC] first token of each chunk


def anchor_bundle(
    w: GDNWeights,
    x: Tensor,
    cu_seqlens: list[int],
    anchors: list[int],
    chunk_size: int = 64,
) -> AnchorBundle:
    inp = gdn_inputs(w, x, cu_seqlens)
    return AnchorBundle(
        states=ref.anchor_states(
            inp.k, inp.v, inp.beta, inp.g, cu_seqlens, anchors, chunk_size
        ),
        conv_history=ref.conv_history(
            inp.mixed_qkv, cu_seqlens, anchors, width=w.dims.conv_kernel
        ),
    )


def chunk_scan(
    inp: GDNInputs, cu_seqlens: list[int], chunk_size: int = 64
) -> ChunkScan:
    """One sequential pass over the chunks of every document."""
    return chunk_scan_tensors(inp.k, inp.v, inp.beta, inp.g, cu_seqlens, chunk_size)


def chunk_scan_tensors(
    k_all: Tensor,
    v_all: Tensor,
    beta_all: Tensor,
    g_all: Tensor,
    cu_seqlens: list[int],
    chunk_size: int = 64,
) -> ChunkScan:
    """``chunk_scan`` on raw ``[T, Hv, ...]`` recurrence inputs (differentiable).

    WY form: a chunk's writes are ``u = U - W S0``, and ``U``, ``W`` do not
    depend on its start state ``S0``. They come from one triangular solve over
    all chunks, which leaves two matmuls per chunk in the sequential pass.
    Chunks are padded to ``chunk_size`` with ``k = v = beta = g = 0``, which
    writes nothing and does not decay. The pass iterates over ``unbind`` views:
    indexing per chunk would give each chunk a backward that materializes a
    full-size gradient."""
    if cu_seqlens[0] != 0 or cu_seqlens[-1] != k_all.shape[0]:
        raise ValueError(f"cu_seqlens must span all {k_all.shape[0]} tokens")
    device = k_all.device
    firsts, lengths, doc_first = [], [], []
    for start, end in zip(cu_seqlens[:-1], cu_seqlens[1:]):
        for c in range(start, end, chunk_size):
            firsts.append(c)
            lengths.append(min(chunk_size, end - c))
            doc_first.append(c == start)
    chunk_first = torch.tensor(firsts, dtype=torch.long, device=device)
    offsets = torch.arange(chunk_size, device=device)
    valid = offsets < torch.tensor(lengths, device=device)[:, None]  # [NC, C]
    index = (chunk_first[:, None] + offsets).clamp(max=k_all.shape[0] - 1)

    def chunked(x: Tensor) -> Tensor:  # [T, Hv, ...] -> [NC, Hv, C, ...]
        mask = valid.reshape(*valid.shape, *([1] * (x.dim() - 1)))
        return (x[index] * mask).transpose(1, 2)

    k, v, beta, g = (chunked(x) for x in (k_all, v_all, beta_all, g_all))
    cum, gamma = ref.decay_matrix(g)
    eye = torch.eye(chunk_size, dtype=k.dtype, device=device)
    system = eye + beta[..., None] * torch.tril((k @ k.mT) * gamma, diagonal=-1)
    rhs = beta[..., None] * torch.cat([v, torch.exp(cum)[..., None] * k], dim=-1)
    u_free, w = torch.linalg.solve_triangular(system, rhs, upper=False).split(
        [v.shape[-1], k.shape[-1]], dim=-1
    )
    k_to_end = k * torch.exp(cum[..., -1:] - cum)[..., None]
    carry = torch.exp(cum[..., -1])[..., None, None]
    zeros = v_all.new_zeros(k.shape[1], k.shape[-1], v.shape[-1])
    state, starts, writes = zeros, [], []
    for first, u0, wc, kc, cc in zip(
        doc_first,
        u_free.unbind(0),
        w.unbind(0),
        k_to_end.unbind(0),
        carry.unbind(0),
    ):
        if first:
            state = zeros
        u = u0 - wc @ state
        starts.append(state)
        writes.append(u)
        state = cc * state + kc.mT @ u
    return ChunkScan(
        start_state=torch.stack(starts),
        writes=torch.stack(writes).transpose(1, 2)[valid],
        cum=cum.transpose(1, 2)[valid],
        chunk_of=torch.repeat_interleave(
            torch.arange(len(firsts), device=device), valid.sum(-1)
        ),
        chunk_first=chunk_first,
    )


def doc_starts(cu_seqlens: list[int], anchors: Tensor) -> Tensor:
    """First token of each anchor's document."""
    bounds = torch.tensor(cu_seqlens[:-1], dtype=torch.long, device=anchors.device)
    return bounds[torch.searchsorted(bounds, anchors, right=True) - 1]


def states_from_scan(
    scan: ChunkScan, k: Tensor, anchors: Tensor, doc_start: Tensor, chunk_size: int
) -> Tensor:
    """Batched closed form for all anchors -> ``[N, Hv, dk, dv]``."""
    t = (anchors - 1).clamp(min=0)
    chunk = scan.chunk_of[t]
    j = scan.chunk_first[chunk][:, None] + torch.arange(chunk_size, device=k.device)
    valid = (j <= t[:, None]) & (anchors > doc_start)[:, None]  # [N, C]
    j = j.clamp(max=k.shape[0] - 1)
    cum_t = scan.cum[t]  # [N, Hv]
    diff = (cum_t[:, None, :] - scan.cum[j]).masked_fill(
        ~valid[..., None], float("-inf")
    )
    written = torch.einsum("nch,nchk,nchv->nhkv", torch.exp(diff), k[j], scan.writes[j])
    # An anchor at its document's start gets the zero state: every write is
    # masked above, and the carry is zeroed here.
    carry = torch.exp(cum_t).masked_fill((anchors == doc_start)[:, None], 0.0)
    return written.addcmul_(carry[:, :, None, None], scan.start_state[chunk])


def conv_history_batched(
    mixed: Tensor, anchors: Tensor, doc_start: Tensor, width: int
) -> Tensor:
    """Pre-conv rows ``a - width + 1 .. a - 1`` per anchor, zero before the document."""
    idx = anchors[:, None] - (width - 1) + torch.arange(width - 1, device=mixed.device)
    keep = (idx >= doc_start[:, None])[..., None]
    return mixed[idx.clamp(min=0)] * keep


def anchor_bundle_fast(
    w: GDNWeights,
    x: Tensor,
    cu_seqlens: list[int],
    anchors: Tensor,
    chunk_size: int = 64,
    anchor_block: int = 128,
    scan_fn: Callable[[GDNInputs, list[int], int], ChunkScan] | None = None,
    state_dtype: torch.dtype | None = None,
    states_fn: Callable[..., Tensor] | None = None,
) -> AnchorBundle:
    """Same result as ``anchor_bundle``, batched over anchors (``anchors`` is a
    long tensor on ``x.device``; ``anchor_block`` bounds the gathered memory).
    ``scan_fn`` replaces the torch ``chunk_scan``, e.g. ``fla_scan.fla_chunk_scan``,
    and ``states_fn`` the torch closed form, e.g. ``anchor_states.anchor_states``;
    the states are written in ``state_dtype`` when given."""
    inp = gdn_inputs(w, x, cu_seqlens)
    scan = (scan_fn or chunk_scan)(inp, cu_seqlens, chunk_size)
    doc_start = doc_starts(cu_seqlens, anchors)
    history = conv_history_batched(
        inp.mixed_qkv, anchors, doc_start, w.dims.conv_kernel
    )
    if states_fn is not None:
        states = states_fn(scan, inp.k, anchors, doc_start, chunk_size, state_dtype)
        return AnchorBundle(states=states, conv_history=history)
    states = None
    for i in range(0, anchors.shape[0], anchor_block):
        block = states_from_scan(
            scan,
            inp.k,
            anchors[i : i + anchor_block],
            doc_start[i : i + anchor_block],
            chunk_size,
        )
        if states is None:
            states = block.new_empty(
                (anchors.shape[0], *block.shape[1:]), dtype=state_dtype or block.dtype
            )
        states[i : i + anchor_block] = block
    assert states is not None, "no anchors"
    return AnchorBundle(states=states, conv_history=history)
