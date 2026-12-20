# Copyright (c) Meta Platforms, Inc. and affiliates.

"""GPU chunk scans with fla kernels: a drop-in ``chunk_scan`` for
``state_recompute.anchor_bundle_fast``.

Uses fla-core 0.5.2 internals (the pieces of ``chunk_gated_delta_rule_fwd``
before the output kernel): chunk-start states ``h`` and effective writes
``v_new``. fla computes in TF32 on sm80+, so states match the fp32 reference
to ~1e-3, below the bf16 serving path's own error.
"""

from __future__ import annotations

import torch
from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_intra
from fla.ops.utils import chunk_local_cumsum
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.index import prepare_chunk_indices

from .qwen35_gdn import GDNInputs
from .state_recompute import ChunkScan


def _chunk_layout(
    cu_seqlens: list[int], chunk_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(chunk_of [T], chunk_first [NC])`` with chunks restarting at each document."""
    firsts = [
        c
        for s, e in zip(cu_seqlens[:-1], cu_seqlens[1:])
        for c in range(s, e, chunk_size)
    ]
    first = torch.tensor(firsts, dtype=torch.long, device=device)
    tokens = torch.arange(cu_seqlens[-1], device=device)
    return torch.searchsorted(first, tokens, right=True) - 1, first


def fla_chunk_scan(
    inp: GDNInputs, cu_seqlens: list[int], chunk_size: int = 64
) -> ChunkScan:
    cu = torch.tensor(cu_seqlens, dtype=torch.long, device=inp.k.device)
    indices = prepare_chunk_indices(cu, chunk_size)
    # fla kernels assume contiguous [B, T, H, D]; v is a view of the split conv output.
    k, v, beta, g = (
        t.float().contiguous()[None] for t in (inp.k, inp.v, inp.beta, inp.g)
    )
    g2 = chunk_local_cumsum(
        g, chunk_size=chunk_size, scale=RCP_LN2, cu_seqlens=cu, chunk_indices=indices
    )
    w, u, _ = chunk_gated_delta_rule_fwd_intra(
        k=k,
        v=v,
        g=g2,
        beta=beta,
        cu_seqlens=cu,
        chunk_size=chunk_size,
        chunk_indices=indices,
    )
    h, v_new, _ = chunk_gated_delta_rule_fwd_h(
        k=k,
        w=w,
        u=u,
        g=g2,
        initial_state=None,
        output_final_state=False,
        cu_seqlens=cu,
        chunk_indices=indices,
        chunk_size=chunk_size,
    )
    chunk_of, chunk_first = _chunk_layout(cu_seqlens, chunk_size, inp.k.device)
    total = torch.cumsum(
        inp.g.double(), dim=0
    )  # float64: no cancellation over long docs
    before = torch.where(
        (chunk_first > 0)[:, None], total[(chunk_first - 1).clamp(min=0)], 0.0
    )
    cum = (total - before[chunk_of]).to(inp.g.dtype)
    return ChunkScan(
        start_state=h[0].to(inp.v.dtype),
        writes=v_new[0].to(inp.v.dtype),
        cum=cum,
        chunk_of=chunk_of,
        chunk_first=chunk_first,
    )
