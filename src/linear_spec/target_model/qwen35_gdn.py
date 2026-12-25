# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Qwen3.5 GatedDeltaNet layer in plain torch.

Mirrors transformers' ``Qwen3_5GatedDeltaNet`` (``input_layernorm`` included)
on packed varlen inputs: ``x [T, hidden]`` with ``cu_seqlens`` document
boundaries, zero conv padding and zero recurrent state at each document start.
The recurrence is the exact chunked closed form from ``ops.gdn_block_ref``, so
everything runs in the dtype of the weights (fp32 or fp64) without fla.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from ..ops import gdn_block_ref as ref


@dataclass(frozen=True)
class GDNDims:
    hidden_size: int
    num_k_heads: int
    num_v_heads: int
    head_k_dim: int
    head_v_dim: int
    conv_kernel: int = 4
    rms_eps: float = 1e-6

    @property
    def key_dim(self) -> int:
        return self.num_k_heads * self.head_k_dim

    @property
    def value_dim(self) -> int:
        return self.num_v_heads * self.head_v_dim

    @property
    def conv_dim(self) -> int:
        return 2 * self.key_dim + self.value_dim

    @classmethod
    def from_text_config(cls, config: Mapping[str, Any]) -> GDNDims:
        """From a Qwen3.5 (text) ``config.json`` dict."""
        return cls(
            hidden_size=int(config["hidden_size"]),
            num_k_heads=int(config["linear_num_key_heads"]),
            num_v_heads=int(config["linear_num_value_heads"]),
            head_k_dim=int(config["linear_key_head_dim"]),
            head_v_dim=int(config["linear_value_head_dim"]),
            conv_kernel=int(config["linear_conv_kernel_dim"]),
            rms_eps=float(config["rms_norm_eps"]),
        )


@dataclass(frozen=True)
class GDNWeights:
    """One target GDN layer. Matrices are ``[out, in]`` like ``nn.Linear``."""

    dims: GDNDims
    input_norm: Tensor  # [hidden], applied as (1 + w)
    in_proj_qkv: Tensor  # [conv_dim, hidden]
    in_proj_z: Tensor  # [value_dim, hidden]
    in_proj_b: Tensor  # [num_v_heads, hidden]
    in_proj_a: Tensor  # [num_v_heads, hidden]
    conv1d: Tensor  # [conv_dim, conv_kernel]
    a_log: Tensor  # [num_v_heads]
    dt_bias: Tensor  # [num_v_heads]
    norm: Tensor  # [head_v_dim], gated RMSNorm weight (plain multiplier)
    out_proj: Tensor  # [hidden, value_dim]

    def to(self, dtype: torch.dtype, device: torch.device | str) -> GDNWeights:
        moved = {
            f.name: getattr(self, f.name).to(device=device, dtype=dtype)
            for f in fields(self)
            if f.name != "dims"
        }
        return GDNWeights(dims=self.dims, **moved)


@dataclass(frozen=True)
class GDNInputs:
    """Per-token recurrence inputs of one layer (packed ``[T, ...]``)."""

    mixed_qkv: Tensor  # [T, conv_dim] pre-conv projections (conv-state source)
    q: Tensor  # [T, Hv, dk], L2-normalized, scaled by dk**-0.5, expanded to Hv
    k: Tensor  # [T, Hv, dk], L2-normalized, expanded to Hv
    v: Tensor  # [T, Hv, dv]
    beta: Tensor  # [T, Hv]
    g: Tensor  # [T, Hv] per-token log-decay
    z: Tensor  # [T, Hv, dv] output gate


def rms_norm_offset(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """``Qwen3_5RMSNorm``: ``x / rms(x) * (1 + w)``."""
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + weight)


def l2norm(x: Tensor, eps: float = 1e-6) -> Tensor:
    """fla / transformers ``l2norm`` (eps inside the square root)."""
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def causal_conv(
    mixed: Tensor, weight: Tensor, cu_seqlens: list[int], history: Tensor | None = None
) -> Tensor:
    """Depthwise causal conv + SiLU on ``[T, C]``, one document at a time.

    Documents are zero-padded on the left. With ``history [kernel - 1, C]`` (a
    conv state), ``cu_seqlens`` must describe a single segment that continues
    right after those rows.
    """
    lags = weight.shape[-1] - 1
    if history is not None and len(cu_seqlens) != 2:
        raise ValueError("history requires a single segment")
    out = torch.empty_like(mixed)
    for start, end in zip(cu_seqlens[:-1], cu_seqlens[1:]):
        seg = mixed[start:end]
        left = history if history is not None else seg.new_zeros(lags, seg.shape[1])
        padded = torch.cat([left.to(seg), seg]).T[None]
        conv = F.conv1d(padded, weight[:, None, :], groups=seg.shape[1])[0].T
        out[start:end] = F.silu(conv)
    return out


def gdn_inputs(
    w: GDNWeights, x: Tensor, cu_seqlens: list[int], history: Tensor | None = None
) -> GDNInputs:
    """Norm, projections, conv, gates, and head layout of one layer."""
    d = w.dims
    h = rms_norm_offset(x, w.input_norm, d.rms_eps)
    mixed = h @ w.in_proj_qkv.T
    conv = causal_conv(mixed, w.conv1d, cu_seqlens, history)
    q, k, v = torch.split(conv, [d.key_dim, d.key_dim, d.value_dim], dim=-1)
    length, ratio = x.shape[0], d.num_v_heads // d.num_k_heads
    q = q.reshape(length, d.num_k_heads, d.head_k_dim).repeat_interleave(ratio, dim=1)
    k = k.reshape(length, d.num_k_heads, d.head_k_dim).repeat_interleave(ratio, dim=1)
    g = -torch.exp(w.a_log) * F.softplus(h @ w.in_proj_a.T + w.dt_bias)
    return GDNInputs(
        mixed_qkv=mixed,
        q=l2norm(q) * d.head_k_dim**-0.5,
        k=l2norm(k),
        v=v.reshape(length, d.num_v_heads, d.head_v_dim),
        beta=torch.sigmoid(h @ w.in_proj_b.T),
        g=g,
        z=(h @ w.in_proj_z.T).reshape(length, d.num_v_heads, d.head_v_dim),
    )


def recurrence(
    inp: GDNInputs,
    cu_seqlens: list[int],
    initial_state: Tensor | None = None,
    chunk_size: int = 64,
) -> tuple[Tensor, Tensor]:
    """Exact gated delta rule per document, chunk by chunk.

    Returns ``(core [T, Hv, dv], final state per document [D, Hv, dk, dv])``.
    ``initial_state [Hv, dk, dv]`` requires a single segment.
    """
    if initial_state is not None and len(cu_seqlens) != 2:
        raise ValueError("initial_state requires a single segment")
    heads, dk, dv = inp.k.shape[1], inp.k.shape[2], inp.v.shape[2]
    core = torch.empty_like(inp.v)
    finals = []
    for start, end in zip(cu_seqlens[:-1], cu_seqlens[1:]):
        state = (
            initial_state
            if initial_state is not None
            else inp.v.new_zeros(heads, dk, dv)
        )
        for c in range(start, end, chunk_size):
            s = slice(c, min(c + chunk_size, end))
            out, state = ref.causal_block(
                inp.q[s].transpose(0, 1),
                inp.k[s].transpose(0, 1),
                inp.v[s].transpose(0, 1),
                inp.beta[s].T,
                inp.g[s].T,
                state,
            )
            core[s] = out.transpose(0, 1)
        finals.append(state)
    return core, torch.stack(finals)


def gated_output(w: GDNWeights, core: Tensor, z: Tensor) -> Tensor:
    """Gated RMSNorm per head (``Qwen3_5RMSNormGated``) and ``out_proj``."""
    normed = core * torch.rsqrt(core.pow(2).mean(-1, keepdim=True) + w.dims.rms_eps)
    gated = w.norm * normed * F.silu(z)
    return gated.reshape(core.shape[0], -1) @ w.out_proj.T


def gdn_forward(w: GDNWeights, x: Tensor, cu_seqlens: list[int]) -> Tensor:
    """GDN branch output ``[T, hidden]`` (the residual is not added)."""
    inp = gdn_inputs(w, x, cu_seqlens)
    core, _ = recurrence(inp, cu_seqlens)
    return gated_output(w, core, inp.z)


def gdn_block(
    w: GDNWeights, x_block: Tensor, state: Tensor, history: Tensor
) -> tuple[Tensor, Tensor]:
    """Continue the layer over one block ``[C, hidden]`` from a recurrent state
    ``[Hv, dk, dv]`` and conv history ``[kernel - 1, conv_dim]`` (the target's
    state and conv state just before the block). Returns
    ``(output [C, hidden], end state)``."""
    segment = [0, x_block.shape[0]]
    inp = gdn_inputs(w, x_block, segment, history=history)
    core, finals = recurrence(inp, segment, initial_state=state)
    return gated_output(w, core, inp.z), finals[0]
