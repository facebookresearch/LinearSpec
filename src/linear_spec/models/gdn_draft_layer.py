# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Dense Qwen3.5 GDN decoder continued from a prefix state and convolution history."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..ops import gdn_block_ref as ref
from ..target_model.qwen35_gdn import l2norm


@dataclass(frozen=True)
class DraftGDNSpec:
    hidden_size: int
    intermediate_size: int
    num_k_heads: int
    num_v_heads: int
    head_k_dim: int
    head_v_dim: int
    conv_kernel: int = 4
    rms_eps: float = 1e-6

    @property
    def conv_dim(self) -> int:
        return (
            2 * self.num_k_heads * self.head_k_dim + self.num_v_heads * self.head_v_dim
        )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def decay_params(heads: int, init: str) -> tuple[nn.Parameter, nn.Parameter]:
    if init == "hf":
        a = torch.empty(heads).uniform_(1.0, 16.0)
        return nn.Parameter(a.log()), nn.Parameter(torch.ones(heads))
    a = torch.empty(heads).uniform_(0.0, 16.0).clamp(min=1e-4)
    dt = torch.exp(torch.empty(heads).uniform_(math.log(1e-3), math.log(0.1)))
    dt = dt.clamp(min=1e-4)
    # The inverse of softplus, so softplus(dt_bias) = dt ("target" starts from
    # this too and is replaced once the target weights are loaded).
    return nn.Parameter(a.log()), nn.Parameter(dt + torch.log(-torch.expm1(-dt)))


class DraftGDN(nn.Module):
    """GatedDeltaNet mixer over draft blocks with an injected initial state."""

    def __init__(self, spec: DraftGDNSpec) -> None:
        super().__init__()
        self.spec = spec
        h, s = spec.hidden_size, spec
        self.in_proj_qkv = nn.Linear(h, s.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(h, s.num_v_heads * s.head_v_dim, bias=False)
        self.in_proj_b = nn.Linear(h, s.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(h, s.num_v_heads, bias=False)
        self.conv1d = nn.Parameter(
            torch.randn(s.conv_dim, s.conv_kernel) / s.conv_kernel**0.5
        )
        self.a_log, self.dt_bias = decay_params(s.num_v_heads, "hf")
        self.norm = nn.Parameter(torch.ones(s.head_v_dim))
        self.out_proj = nn.Linear(s.num_v_heads * s.head_v_dim, h, bias=False)

    def _heads(self, conv: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        s = self.spec
        n, c = conv.shape[:2]
        key = s.num_k_heads * s.head_k_dim
        q, k, v = torch.split(conv, [key, key, s.num_v_heads * s.head_v_dim], dim=-1)
        ratio = s.num_v_heads // s.num_k_heads
        q = q.reshape(n, c, s.num_k_heads, s.head_k_dim).repeat_interleave(ratio, dim=2)
        k = k.reshape(n, c, s.num_k_heads, s.head_k_dim).repeat_interleave(ratio, dim=2)
        q = l2norm(q) * s.head_k_dim**-0.5
        return q, l2norm(k), v.reshape(n, c, s.num_v_heads, s.head_v_dim)

    def forward(self, h: Tensor, s0: Tensor, history: Tensor) -> Tensor:
        """Mix [N, C, H] blocks from [N, heads, dk, dv] prefix states."""
        s = self.spec
        proj = self.in_proj_qkv(h)
        mixed = torch.cat([history.to(proj.dtype), proj], dim=1)
        # Accumulate the small depthwise convolution in at least float32.
        c, work = h.shape[1], torch.promote_types(proj.dtype, torch.float32)
        acc = mixed[:, :c].to(work) * self.conv1d[:, 0].to(work)
        for j in range(1, s.conv_kernel):
            acc = acc + mixed[:, j : j + c].to(work) * self.conv1d[:, j].to(work)
        q, k, v = self._heads(F.silu(acc).to(proj.dtype))
        b_logit, a_in = self.in_proj_b(h), self.in_proj_a(h)
        beta = torch.sigmoid(b_logit)
        g = -torch.exp(self.a_log) * F.softplus(a_in + self.dt_bias)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # [N, Hv, C, d]
        beta, g = beta.transpose(1, 2), g.transpose(1, 2)  # [N, Hv, C]
        qk = torch.cat([q, k], dim=2)
        reads = (qk.float() @ s0.float()).to(qk.dtype)
        q_s0, k_s0 = reads.split(q.shape[2], dim=2)
        core = ref.causal_block_reads(q, k, v, beta, g, q_s0, k_s0)
        core = core.transpose(1, 2)  # [N, C, Hv, dv]
        z = self.in_proj_z(h).reshape(core.shape)
        normed = core * torch.rsqrt(core.pow(2).mean(-1, keepdim=True) + s.rms_eps)
        return self.out_proj((self.norm * normed * F.silu(z)).flatten(2))


class DraftGDNDecoderLayer(nn.Module):
    """Pre-norm residual GDN and gated MLP."""

    def __init__(self, spec: DraftGDNSpec) -> None:
        super().__init__()
        self.spec = spec
        self.input_layernorm = RMSNorm(spec.hidden_size, spec.rms_eps)
        self.post_attention_layernorm = RMSNorm(spec.hidden_size, spec.rms_eps)
        self.mixer = DraftGDN(spec)
        self.gate_proj = nn.Linear(spec.hidden_size, spec.intermediate_size, bias=False)
        self.up_proj = nn.Linear(spec.hidden_size, spec.intermediate_size, bias=False)
        self.down_proj = nn.Linear(spec.intermediate_size, spec.hidden_size, bias=False)

    def _mlp(self, h: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))

    def forward_state(self, x: Tensor, s0: Tensor, history: Tensor) -> Tensor:
        h = self.input_layernorm(x)
        x = x + self.mixer(h, s0, history)
        return x + self._mlp(self.post_attention_layernorm(x))
