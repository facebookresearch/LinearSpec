# Copyright (c) Meta Platforms, Inc. and affiliates.

"""The per-anchor closed form of ``state_recompute.states_from_scan`` as one
Triton kernel (CUDA).

For anchor ``a`` with ``t = a - 1`` in chunk ``c`` (first token ``c0``) and head
``h``: ``S = exp(G_t) h_c + sum_{c0 <= j <= t} exp(G_t - G_j) k_j u_j^T``, and
zero for an anchor at its document's start. Rather than gathering new tensors
per anchor, each program reads its chunk's rows in place
and computes one ``[dk, BV]`` tile of one anchor's state for one head with one
``tl.dot``, then writes it in its final dtype.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from .state_recompute import ChunkScan


@triton.autotune(
    configs=[
        triton.Config({"BV": bv}, num_warps=warps)
        for bv in (32, 64)
        for warps in (4, 8)
    ],
    key=["C", "K", "V", "DOT_F32"],
)
@triton.jit
def _anchor_states_kernel(
    start,
    keys,
    writes,
    cum,
    chunk_of,
    chunk_first,
    anchors,
    doc_start,
    out,
    heads,
    s_start_c,
    s_start_h,
    s_keys_t,
    s_keys_h,
    s_writes_t,
    s_writes_h,
    s_cum_t,
    s_cum_h,
    s_out_n,
    s_out_h,
    C: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    DOT_F32: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // heads
    h = pid % heads
    offs_k = tl.arange(0, K)
    offs_v = tl.program_id(1) * BV + tl.arange(0, BV)
    mask_v = offs_v < V
    a = tl.load(anchors + n)
    first = tl.load(doc_start + n)
    t = tl.maximum(a - 1, 0)
    c = tl.load(chunk_of + t)
    rows = tl.load(chunk_first + c) + tl.arange(0, C)
    # Rows after t are the anchor's future; an anchor at its document's start
    # has no past at all.
    valid = (rows <= t) & (a > first)
    g_t = tl.load(cum + t * s_cum_t + h * s_cum_h)
    g = tl.load(cum + rows * s_cum_t + h * s_cum_h, mask=valid, other=0.0)
    decay = tl.where(valid, tl.exp(g_t - g), 0.0)
    k = tl.load(
        keys + rows[:, None] * s_keys_t + h * s_keys_h + offs_k[None, :],
        mask=valid[:, None],
        other=0.0,
    )
    u = tl.load(
        writes + rows[:, None] * s_writes_t + h * s_writes_h + offs_v[None, :],
        mask=valid[:, None] & mask_v[None, :],
        other=0.0,
    )
    kd = k.to(tl.float32) * decay[:, None]
    if DOT_F32:
        acc = tl.dot(tl.trans(kd), u.to(tl.float32), input_precision="ieee")
    else:
        acc = tl.dot(tl.trans(kd.to(tl.bfloat16)), u.to(tl.bfloat16))
    tile = offs_k[:, None] * V + offs_v[None, :]
    s0 = tl.load(
        start + c * s_start_c + h * s_start_h + tile, mask=mask_v[None, :], other=0.0
    )
    state = tl.where(a > first, tl.exp(g_t) * s0.to(tl.float32) + acc, 0.0)
    tl.store(
        out + n * s_out_n + h * s_out_h + tile,
        state.to(out.dtype.element_ty),
        mask=mask_v[None, :],
    )


def anchor_states(
    scan: ChunkScan,
    k: Tensor,
    anchors: Tensor,
    doc_start: Tensor,
    chunk_size: int,
    state_dtype: torch.dtype | None = None,
) -> Tensor:
    """``states_from_scan`` for every anchor at once -> ``[N, Hv, dk, dv]`` in
    ``state_dtype`` (default: the scan's). Accumulates in fp32. A bf16 scan
    (the fla scan under autocast) multiplies ``k_j u_j^T`` on bf16 tensor cores,
    as the torch version's einsum does under autocast; an fp32 scan in fp32."""
    start = scan.start_state.contiguous()
    _, heads, dk, dv = start.shape
    for name, size in (("dk", dk), ("dv", dv), ("chunk_size", chunk_size)):
        if size < 16 or size & (size - 1):
            raise ValueError(f"{name}={size}: the kernel needs a power of 2 >= 16")
    keys = k if k.stride(-1) == 1 else k.contiguous()
    writes = scan.writes if scan.writes.stride(-1) == 1 else scan.writes.contiguous()
    out = start.new_empty(
        (anchors.shape[0], heads, dk, dv), dtype=state_dtype or start.dtype
    )
    if anchors.numel() == 0:
        return out
    _anchor_states_kernel[
        lambda meta: (anchors.shape[0] * heads, triton.cdiv(dv, meta["BV"]))
    ](
        start,
        keys,
        writes,
        scan.cum,
        scan.chunk_of,
        scan.chunk_first,
        anchors,
        doc_start,
        out,
        heads,
        start.stride(0),
        start.stride(1),
        keys.stride(0),
        keys.stride(1),
        writes.stride(0),
        writes.stride(1),
        scan.cum.stride(0),
        scan.cum.stride(1),
        out.stride(0),
        out.stride(1),
        C=chunk_size,
        K=dk,
        V=dv,
        DOT_F32=start.dtype == writes.dtype == torch.float32,
    )
    return out
