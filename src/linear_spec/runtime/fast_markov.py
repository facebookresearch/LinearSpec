# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Pack the GDN head weights for the persistent pointer loop."""

from __future__ import annotations

import dataclasses
import torch
from torch import Tensor

BLOCK = 16
STEPS = BLOCK - 1


@dataclasses.dataclass(frozen=True)
class HeadWeights:
    """``GDNMarkovHead``'s weights rearranged for the serving loop. The input
    projections are stacked as rows ``[q (Hk*dk) | k (Hk*dk) | v (Hv*dv) | beta
    (Hv) | decay (Hv)]`` and split by input columns into the token part
    (``w_tok [P, R]``) and the hidden part (``w_hid [P, H]``)."""

    w_tok: Tensor
    w_hid: Tensor
    emb: Tensor  # [V_in, R] token embedding
    a_log: Tensor  # [Hv] fp32 (holds the module's values)
    dt_bias: Tensor  # [Hv] fp32 (holds the module's values)
    w_out: Tensor  # [R, Hv * dv]
    w_bias: Tensor  # [V, R]
    num_k_heads: int
    num_v_heads: int
    head_k_dim: int
    head_v_dim: int
    rank: int
    eps: float

    @property
    def key(self) -> int:
        return self.num_k_heads * self.head_k_dim

    @property
    def rows(self) -> int:
        return 2 * self.key + self.num_v_heads * (self.head_v_dim + 2)


def head_weights(head: torch.nn.Module) -> HeadWeights:
    rank = head.token.weight.shape[1]
    w = torch.cat([head.qkv.weight, head.beta.weight, head.decay.weight], dim=0)
    return HeadWeights(
        w_tok=w[:, :rank].contiguous(),
        w_hid=w[:, rank:].contiguous(),
        emb=head.token.weight.contiguous(),
        a_log=head.a_log.detach().float().contiguous(),
        dt_bias=head.dt_bias.detach().float().contiguous(),
        w_out=head.out.weight.contiguous(),
        w_bias=head.bias.weight.contiguous(),
        num_k_heads=head.num_k_heads,
        num_v_heads=head.num_v_heads,
        head_k_dim=head.head_k_dim,
        head_v_dim=head.head_v_dim,
        rank=rank,
        eps=head.eps,
    )
