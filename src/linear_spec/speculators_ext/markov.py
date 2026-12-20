# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Sequential heads that condition each block slot on the token before it.

A one-pass drafter predicts every slot of a block from mask tokens, so slot j
does not see the token at j - 1 that it continues. A Markov head adds a logit
bias computed from that token. Training and teacher-forced evaluation feed the
block's true tokens: a slot only counts while every earlier slot is accepted,
and there the drafts equal them. Serving runs the head slot by slot on its own
drafts (``GDNMarkovHead.step``).

- ``gdn``: ``GDNMarkovHead``. The previous tokens are written, one per slot,
  into a copy of a target GDN layer's state at the anchor, and each slot reads
  that memory with a query from its hidden state and its previous token. A
  step costs O(1) in the context length, as the target's state already holds
  the context.

A ``gdn`` head can carry a gated closed-loop bigram pointer (``BigramPointer``,
``markov_pointer``): an exact token-addressed read that the head's inputs lack.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn, Tensor

from ..models.gdn_draft_layer import decay_params
from ..models.pointer import PointerInputs, SLOT_FEATURES
from ..ops import gdn_block_ref as ref
from ..target_model.qwen35_gdn import l2norm


class BigramPointer(nn.Module):
    """A gated closed-loop bigram pointer for a ``GDNMarkovHead``.
    Where a slot's pointer fires (``models.pointer``), a gate
    ``g = sigmoid(MLP(.))`` reads:

    - the slot features (``SLOT_FEATURES``: fires, recency, match length,
      successor in the context, previous occurrence agreeing, slot) and the
      successor's base and head logits (detached, / 16);
    - the successor's token embedding (the head's own ``token`` table) and the
      target's value at the successor (final attention KV, RMS-normed per head; zero
      for a successor in the path, whose value the KV does not hold);
    - the slot's hidden state and the head's bias factor (detached): the head's
      confidence.

    The pointer then adds ``g * softplus(scale)`` to the successor's logit (an
    exact token-addressed boost) and ``g * value([embedding; KV value])`` to the
    head's rank-``rank`` bias factor (``value`` starts at zero). With the gate
    closed (``closed``), the head is the plain head."""

    GATE_BIAS = -3.0  # the gate starts at sigmoid(-3) = 0.047
    BOOST = 4.0  # softplus(scale) at initialization

    def __init__(
        self, *, rank: int, hidden: int, kv_heads: int, head_dim: int, width: int
    ) -> None:
        super().__init__()
        self.kv_heads, self.head_dim = kv_heads, head_dim
        kv = kv_heads * head_dim
        self.value = nn.Linear(rank + kv, rank, bias=False)
        nn.init.zeros_(self.value.weight)
        self.gate_in = nn.Linear(SLOT_FEATURES + 2 + 2 * rank + kv + hidden, width)
        self.gate_out = nn.Linear(width, 1)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.constant_(self.gate_out.bias, self.GATE_BIAS)
        self.scale = nn.Parameter(torch.tensor(math.log(math.expm1(self.BOOST))))
        self.closed = False

    def gate(
        self,
        low: Tensor,
        hidden: Tensor,
        embed: Tensor,
        values: Tensor,
        inputs: PointerInputs,
        bias_weight: Tensor,
    ) -> Tensor:
        """``g [N, C]`` (fp32), zero where the pointer does not fire."""
        succ = bias_weight.detach()[inputs.ids].float()
        head_logit = (low.detach().float() * succ).sum(-1, keepdim=True)
        x = torch.cat(
            [
                inputs.features.float(),
                head_logit / 16,
                embed.float(),
                values,
                hidden.detach().float(),
                low.detach().float(),
            ],
            dim=-1,
        )
        h = F.silu(self.gate_in(x.to(self.gate_in.weight.dtype)))
        return torch.sigmoid(self.gate_out(h).squeeze(-1).float()) * inputs.found

    def forward(
        self,
        low: Tensor,
        hidden: Tensor,
        token: nn.Embedding,
        bias_weight: Tensor,
        inputs: PointerInputs,
    ) -> tuple[Tensor, Tensor | None]:
        """``(low', boost)``: the head's bias factor ``low [N, C, rank]`` plus the
        gated pointer read, and the gated boost ``[N, C]`` (fp32) of each slot's
        successor logit (``inputs.ids``); ``(low, None)`` with the gate closed."""
        if self.closed:
            return low, None
        embed = token(inputs.ids)
        v = inputs.values.float()
        v = (v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + 1e-6)).flatten(-2)
        g = self.gate(low, hidden, embed, v, inputs, bias_weight)
        x = torch.cat([embed.float(), v], dim=-1).to(self.value.weight.dtype)
        read = self.value(x).float()
        low = (low.float() + g[..., None] * read).to(low.dtype)
        return low, g * F.softplus(self.scale.float())


class GDNMarkovHead(nn.Module):
    """A gated delta-rule memory over the block's previous tokens, starting
    from a target GDN layer's state ``[N, Hv, dk, dv]``. Its input per slot is
    the previous token's rank-``rank`` embedding and the slot's hidden state;
    its output is a low-rank logit bias, zero at initialization (``out``)."""

    def __init__(
        self,
        *,
        vocab_in: int,
        vocab_out: int,
        hidden: int,
        rank: int,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        eps: float = 1e-6,
        pointer_kv: tuple[int, int] | None = None,
        pointer_width: int = 128,
    ) -> None:
        super().__init__()
        if num_v_heads % num_k_heads:
            raise ValueError("num_v_heads must be a multiple of num_k_heads")
        self.num_k_heads, self.num_v_heads = num_k_heads, num_v_heads
        self.head_k_dim, self.head_v_dim, self.eps = head_k_dim, head_v_dim, eps
        self.token = nn.Embedding(vocab_in, rank)
        nn.init.normal_(self.token.weight, std=0.01)  # as DSpark's W1
        width, key = rank + hidden, num_k_heads * head_k_dim
        self.qkv = nn.Linear(width, 2 * key + num_v_heads * head_v_dim, bias=False)
        self.beta = nn.Linear(width, num_v_heads, bias=False)
        self.decay = nn.Linear(width, num_v_heads, bias=False)
        self.a_log, self.dt_bias = decay_params(num_v_heads, "fla")
        self.out = nn.Linear(num_v_heads * head_v_dim, rank, bias=False)
        nn.init.zeros_(self.out.weight)
        self.bias = nn.Linear(rank, vocab_out, bias=False)
        self.pointer: BigramPointer | None = None
        if pointer_kv is not None:  # (KV heads, head dim) of the layer it reads
            self.pointer = BigramPointer(
                rank=rank,
                hidden=hidden,
                kv_heads=pointer_kv[0],
                head_dim=pointer_kv[1],
                width=pointer_width,
            )

    def _inputs(
        self, prev_ids: Tensor, hidden: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """``q, k [..., Hv, dk]`` (normalized, ``q`` scaled), ``v [..., Hv, dv]``,
        ``beta, g [..., Hv]`` for previous tokens ``[...]`` and hidden ``[..., H]``."""
        x = torch.cat([self.token(prev_ids).to(hidden.dtype), hidden], dim=-1)
        key = self.num_k_heads * self.head_k_dim
        q, k, v = self.qkv(x).split([key, key, self.num_v_heads * self.head_v_dim], -1)
        ratio = self.num_v_heads // self.num_k_heads
        shape = (*x.shape[:-1], self.num_k_heads, self.head_k_dim)
        q = q.reshape(shape).repeat_interleave(ratio, dim=-2)
        k = k.reshape(shape).repeat_interleave(ratio, dim=-2)
        q = l2norm(q) * self.head_k_dim**-0.5
        v = v.reshape(*x.shape[:-1], self.num_v_heads, self.head_v_dim)
        beta = torch.sigmoid(self.beta(x))
        g = -torch.exp(self.a_log) * F.softplus(self.decay(x) + self.dt_bias)
        return q, l2norm(k), v, beta, g

    def _low(self, reads: Tensor) -> Tensor:
        """The bias's rank-``rank`` factor from the memory reads ``[..., Hv, dv]``."""
        normed = reads * torch.rsqrt(reads.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.out(normed.flatten(-2).to(self.out.weight.dtype))

    def _bias(self, reads: Tensor) -> Tensor:
        """Logit bias from the memory reads ``[..., Hv, dv]``."""
        return self.bias(self._low(reads))

    def initial_state(self, s0: Tensor) -> Tensor:
        """The memory starts in the target's coordinates."""
        return s0

    def _reads(
        self, prev_ids: Tensor, hidden: Tensor, s0: Tensor, first: int
    ) -> Tensor:
        """Teacher-forced memory reads ``[N, C - first, Hv, dv]``."""
        s0 = self.initial_state(s0)
        q, k, v, beta, g = self._inputs(prev_ids[:, first:], hidden[:, first:])
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # [N, Hv, C', d]
        beta, g = beta.transpose(1, 2), g.transpose(1, 2)
        qk = torch.cat([q, k], dim=2)
        q_s0, k_s0 = (qk @ s0.to(qk.dtype)).split(q.shape[2], dim=2)
        return ref.causal_block_reads(q, k, v, beta, g, q_s0, k_s0).transpose(1, 2)

    def _check_pointer(self, pointer: PointerInputs | None) -> bool:
        """Whether the pointer acts (inputs given, gate open)."""
        if pointer is not None and self.pointer is None:
            raise ValueError("pointer inputs for a head built without a pointer")
        return (
            pointer is not None and self.pointer is not None and not self.pointer.closed
        )

    def forward(
        self,
        prev_ids: Tensor,
        hidden: Tensor,
        s0: Tensor,
        skip_first: bool = True,
        pointer: PointerInputs | None = None,
    ) -> Tensor | tuple[Tensor, Tensor | None]:
        """Teacher-forced bias ``[N, C, V]`` for previous tokens ``[N, C]`` and
        slot hidden states ``[N, C, H]``. ``skip_first``: slot 0 is outside the
        loss and its previous token is slot 1's (the anchor), so it is neither
        written nor biased. With ``pointer`` inputs: ``(bias, boost)``, the
        pointer's gated boost ``[N, C]`` of each slot's successor logit
        (``None`` with the gate closed) to add after the bias."""
        if self._check_pointer(pointer):
            low, boost = self.low_rank(prev_ids, hidden, s0, skip_first, pointer)
            return self.bias(low), boost
        first = int(skip_first)
        bias = self._bias(self._reads(prev_ids, hidden, s0, first))
        if first:
            bias = torch.cat([bias.new_zeros(bias[:, :1].shape), bias], dim=1)
        return bias if pointer is None else (bias, None)

    def low_rank(
        self,
        prev_ids: Tensor,
        hidden: Tensor,
        s0: Tensor,
        skip_first: bool = True,
        pointer: PointerInputs | None = None,
    ) -> Tensor | tuple[Tensor, Tensor | None]:
        """``z [N, C, rank]`` with ``forward(...) == self.bias(z)``: the bias without
        its ``[N, C, V]`` product, for a CE that forms the logits in row chunks.
        With ``pointer`` inputs: ``(z, boost)`` as ``forward``'s."""
        first = int(skip_first)
        low = self._low(self._reads(prev_ids, hidden, s0, first))
        if first:
            low = torch.cat([low.new_zeros(low[:, :1].shape), low], dim=1)
        if not self._check_pointer(pointer):
            return low if pointer is None else (low, None)
        assert self.pointer is not None and pointer is not None
        return self.pointer(low, hidden, self.token, self.bias.weight, pointer)

    def step(
        self, prev_id: Tensor, hidden: Tensor, state: Tensor
    ) -> tuple[Tensor, Tensor]:
        """One slot when serving: write ``prev_id [N]`` into ``state [N, Hv, dk,
        dv]``, read it with ``hidden [N, H]``'s query; returns ``(bias [N, V],
        new state)``."""
        low, state = self.step_low_rank(prev_id, hidden, state)
        return self.bias(low), state

    def step_low_rank(
        self, prev_id: Tensor, hidden: Tensor, state: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Advance once, leaving the low-rank read available to the pointer."""
        q, k, v, beta, g = (t.float() for t in self._inputs(prev_id, hidden))
        state = state.float() * torch.exp(g)[..., None, None]
        u = beta[..., None] * (v - torch.einsum("nhkv,nhk->nhv", state, k))
        state = state + torch.einsum("nhk,nhv->nhkv", k, u)
        return self._low(torch.einsum("nhkv,nhk->nhv", state, q)), state
