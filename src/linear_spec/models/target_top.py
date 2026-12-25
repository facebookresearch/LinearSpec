# Copyright (c) Meta Platforms, Inc. and affiliates.

"""The target's own top layers, continued over draft blocks.

A top-of-target continuation drafter ends in target layers ``m .. L-1`` with
the target's weights, and each starts from what the target holds after the
anchor's context:

- a GDN layer starts from the layer's recurrent state and conv state (see
  ``LinearSpecDraftModel.target_bundles``), through ``DraftGDNDecoderLayer``
  with the target's weights;
- the attention layer (Qwen3.5's gated, partially rotary attention) attends to
  the context's keys and values, computed from the layer's captured inputs,
  and causally to the block.

Its blocks are the learned estimates of ``x^{(m)}`` at the anchor and the
following slots; given the true ones it reproduces the target exactly.
"""

from __future__ import annotations

import functools
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn, Tensor
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from ..target_model import checkpoint
from .gdn_draft_layer import DraftGDNDecoderLayer, DraftGDNSpec


def _qwen35() -> Any:
    from transformers.models.qwen3_5 import (  # noqa: PLC0415 (heavy import)
        configuration_qwen3_5,
        modeling_qwen3_5,
    )

    return configuration_qwen3_5, modeling_qwen3_5


def text_config(model_dir: str) -> Any:
    configuration, _ = _qwen35()
    return configuration.Qwen3_5TextConfig(**checkpoint.text_config(model_dir))


def layer_tensors(model_dir: str, layer: int, names: list[str]) -> dict[str, Tensor]:
    """Read only the requested tensors of a local target layer."""
    files = checkpoint.weight_map(model_dir)
    prefix = checkpoint.layer_prefix(files, layer)
    loaded = checkpoint.load_tensors(model_dir, [prefix + n for n in names], files)
    return {n: loaded[prefix + n] for n in names}


def gdn_spec(text: Any) -> DraftGDNSpec:
    return DraftGDNSpec(
        hidden_size=text.hidden_size,
        intermediate_size=text.intermediate_size,
        num_k_heads=text.linear_num_key_heads,
        num_v_heads=text.linear_num_value_heads,
        head_k_dim=text.linear_key_head_dim,
        head_v_dim=text.linear_value_head_dim,
        conv_kernel=text.linear_conv_kernel_dim,
        rms_eps=text.rms_norm_eps,
    )


_MLP = ["mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"]


def _assign(param: Tensor, value: Tensor, keep_trained: bool) -> None:
    """With ``keep_trained``, a trainable parameter is copied only while unset
    (NaN), so trained values loaded from a checkpoint survive."""
    if not keep_trained or not param.requires_grad or param.isnan().any():
        param.copy_(value)


class GDNContinuation(nn.Module):
    """A target GDN decoder layer continued over blocks from the target's
    state and conv history at each anchor."""

    def __init__(self, text: Any) -> None:
        super().__init__()
        self.layer = DraftGDNDecoderLayer(gdn_spec(text))

    @torch.no_grad()
    def load_target(
        self, model_dir: str, layer: int, keep_trained: bool = False
    ) -> None:
        """Copy target layer ``layer``'s weights (``keep_trained``: see ``_assign``)."""
        w = checkpoint.load_gdn_weights(model_dir, layer)
        t = layer_tensors(model_dir, layer, ["post_attention_layernorm.weight", *_MLP])
        m, lay = self.layer.mixer, self.layer
        pairs = [
            (getattr(m, name).weight, getattr(w, name))
            for name in (
                "in_proj_qkv",
                "in_proj_z",
                "in_proj_b",
                "in_proj_a",
                "out_proj",
            )
        ]
        pairs += [
            (m.conv1d, w.conv1d),
            (m.a_log, w.a_log),
            (m.dt_bias, w.dt_bias),
            (m.norm, w.norm),
            # Qwen3.5 norms are (1 + w)
            (lay.input_layernorm.weight, 1.0 + w.input_norm),
            (
                lay.post_attention_layernorm.weight,
                1.0 + t["post_attention_layernorm.weight"],
            ),
        ]
        pairs += [
            (lay.gate_proj.weight, t["mlp.gate_proj.weight"]),
            (lay.up_proj.weight, t["mlp.up_proj.weight"]),
            (lay.down_proj.weight, t["mlp.down_proj.weight"]),
        ]
        for param, value in pairs:
            _assign(param, value, keep_trained)

    def forward(self, x: Tensor, state: Tensor, history: Tensor) -> Tensor:
        """``x [N, C, hidden]``, the target's ``state [N, Hv, dk, dv]`` and conv
        ``history [N, kernel - 1, conv_dim]`` at each anchor. Under bf16 autocast,
        as in training (the block's triangular solve runs in fp32)."""
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            return self.layer.forward_state(x, state, history.to(x.dtype)).to(x.dtype)


def lagged_read(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    anchors: Tensor,
    documents: Tensor,
    rows: int,
    topk: int,
    scale: float,
    window: int = 0,
) -> Tensor:
    """Row ``b`` of each block reads ``sum_i w_i v[p_i + b]``: ``p_i`` are the
    top-k context positions of the anchor's query (same document, before the
    anchor), and ``w`` their softmax weights, renormalized over the ``i`` with
    ``p_i + b`` still before the anchor (a row with none reads zeros).
    ``q [N, H, d]``, ``k, v [Hkv, T, d]`` -> ``[N, rows, H, d]``."""
    n, h, _ = q.shape
    hkv, t, _ = k.shape
    kh = k.repeat_interleave(h // hkv, dim=0)
    vh = v.repeat_interleave(h // hkv, dim=0)
    scores = torch.einsum("nhd,htd->nht", q.float(), kh.float()) * scale
    pos = torch.arange(t, device=q.device)
    valid = (pos[None] < anchors[:, None]) & (
        documents[None] == documents[anchors][:, None]
    )
    if window:
        # Select top-k *inside* the window. Successors only move forward.
        valid = valid & (pos[None] >= anchors[:, None] - window)
    scores = scores.masked_fill(~valid[:, None], float("-inf"))
    top, idx = scores.topk(min(topk, t), dim=-1)
    heads = torch.arange(h, device=q.device)[None, :, None]
    reads = []
    for b in range(rows):
        at = idx + b
        ok = (at < anchors[:, None, None]) & torch.isfinite(top)
        w = torch.nan_to_num(torch.softmax(top.masked_fill(~ok, float("-inf")), -1))
        vals = vh[heads, at.clamp(max=t - 1)].float()
        reads.append(torch.einsum("nhk,nhkd->nhd", w, vals))
    return torch.stack(reads, dim=1)


def context_block_flex(
    qb: Tensor,
    kc: Tensor,
    vc: Tensor,
    kb: Tensor,
    vb: Tensor,
    anchors: Tensor,
    documents: Tensor,
    n: int,
    c: int,
    bidirectional: bool,
    scale: float,
    window: int = 0,
) -> Tensor:
    """Block queries ``qb [1, heads, N * C, d]`` over the context's keys and
    values ``kc, vc [1, kv_heads, T, d]`` (same document, before the anchor)
    and the block's own ``kb, vb [1, kv_heads, N * C, d]`` (across the block
    with ``bidirectional``, else causally), in two flex attention calls merged
    by their log-sum-exps. The separate calls avoid differentiating the
    frozen context's K/V path during the block's backward pass."""
    anchor_doc = documents[anchors]

    def in_context(q: Tensor, kv: Tensor) -> Tensor:
        blk = (q // c).clamp(max=n - 1)  # the block mask pads queries to 128
        ok = (kv < anchors[blk]) & (
            documents[kv.clamp(max=documents.shape[0] - 1)] == anchor_doc[blk]
        )
        return ok & (kv >= anchors[blk] - window) if window > 0 else ok

    def in_block(q: Tensor, kv: Tensor) -> Tensor:
        same = kv // c == q // c
        return same if bidirectional else same & (kv % c <= q % c)

    outs, lses = [], []
    for mask, k, v in ((in_context, kc, vc), (in_block, kb, vb)):
        block_mask = create_block_mask(
            lambda b, h, q, kv, mask=mask: mask(q, kv),
            1,
            None,
            n * c,
            k.shape[2],
            device=qb.device,
        )
        o, lse = flex_attention(
            qb,
            k,
            v,
            block_mask=block_mask,
            scale=scale,
            enable_gqa=True,
            return_lse=True,
        )
        outs.append(o)
        lses.append(lse)
    top = torch.maximum(lses[0], lses[1])
    w0, w1 = torch.exp(lses[0] - top), torch.exp(lses[1] - top)
    out = (outs[0] * w0[..., None] + outs[1] * w1[..., None]) / (w0 + w1)[..., None]
    return out.to(qb.dtype)


@functools.cache
def compiled_context_block_flex(
    c: int, bidirectional: bool, scale: float, window: int = 0
) -> Any:
    """``context_block_flex`` compiled, for calls outside a compiled region:
    eagerly, flex attention materializes the whole score matrix
    (``[heads, N * C, T]`` fp32: 94 GiB at 2400 anchors of 16 over a 40 K
    context) and ``create_block_mask`` the whole mask."""

    def attend(
        qb: Tensor,
        kc: Tensor,
        vc: Tensor,
        kb: Tensor,
        vb: Tensor,
        anchors: Tensor,
        documents: Tensor,
        n: int,
    ) -> Tensor:
        return context_block_flex(
            qb, kc, vc, kb, vb, anchors, documents, n, c, bidirectional, scale, window
        )

    return torch.compile(attend, dynamic=True)


class KVPath(nn.Module):
    """A frozen copy of target attention layer ``layer``'s K/V path (input norm,
    ``k_proj``, ``k_norm``, ``v_proj``): the pre-RoPE keys and the values of the
    target's KV cache, from the layer's captured inputs."""

    def __init__(self, config: Any, layer: int) -> None:
        super().__init__()
        _, modeling = _qwen35()
        attn = modeling.Qwen3_5Attention(config, layer)
        norm = modeling.Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.input_layernorm = norm
        self.k_proj, self.k_norm, self.v_proj = attn.k_proj, attn.k_norm, attn.v_proj
        self.head_dim = attn.head_dim
        self.width = config.num_key_value_heads * attn.head_dim
        self.requires_grad_(False)

    @torch.no_grad()
    def load_target(self, model_dir: str, layer: int) -> None:
        own = self.state_dict(keep_vars=True)
        names = {n: n if n.startswith("input_") else f"self_attn.{n}" for n in own}
        loaded = layer_tensors(model_dir, layer, list(names.values()))
        for name, target in names.items():
            own[name].copy_(loaded[target])

    def forward(self, rows: Tensor) -> tuple[Tensor, Tensor]:
        """``[N, KV]`` keys (pre-RoPE) and values of ``rows`` ``[N, hidden]``."""
        h = self.input_layernorm(rows)
        n = rows.shape[0]
        k = self.k_norm(self.k_proj(h).view(n, -1, self.head_dim)).reshape(n, -1)
        return k, self.v_proj(h)


class AttentionContinuation(nn.Module):
    """A Qwen3.5 attention decoder layer whose block queries attend to the
    context's keys and values (from the layer's inputs at the context rows,
    the target's KV cache) and to the block's own: causally, or across the
    whole block with ``bidirectional``. ``lag_heads`` > 0 adds a lagged-value
    group (``lagged_read``) behind a zero-initialized output projection.
    """

    def __init__(
        self,
        config: Any,
        layer: int,
        bidirectional: bool = False,
        lag_heads: int = 0,
        lag_topk: int = 8,
        window: int = 0,
    ) -> None:
        super().__init__()
        self.bidirectional = bidirectional
        self.window = window  # context positions the block queries read (0: all)
        self.lag_heads, self.lag_topk = lag_heads, lag_topk
        if lag_heads:
            if lag_heads % config.num_key_value_heads:
                raise ValueError("lag_heads must be a multiple of the KV heads")
            d = config.head_dim
            self.lag_q = nn.Linear(config.hidden_size, lag_heads * d, bias=False)
            self.lag_norm = nn.RMSNorm(d, eps=config.rms_norm_eps)
            self.lag_o = nn.Linear(lag_heads * d, config.hidden_size, bias=False)
            nn.init.zeros_(self.lag_o.weight)
        _, modeling = _qwen35()
        self.layer = modeling.Qwen3_5DecoderLayer(config, layer)
        self.rotary = modeling.Qwen3_5TextRotaryEmbedding(config)
        self._apply_rotary = modeling.apply_rotary_pos_emb
        self.compiled_attention = True

    @torch.no_grad()
    def load_target(
        self, model_dir: str, layer: int, keep_trained: bool = False
    ) -> None:
        """Copy target layer ``layer``'s weights (``keep_trained``: see ``_assign``)."""
        own = self.layer.state_dict(keep_vars=True)
        loaded = layer_tensors(model_dir, layer, list(own))
        if set(loaded) != set(own):
            raise ValueError(f"target layer {layer}: {sorted(set(own) ^ set(loaded))}")
        for name, value in loaded.items():
            _assign(own[name], value, keep_trained)

    def _rope(self, x: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
        if positions.dim() == 2 and positions.shape[0] == 3:  # M-RoPE [3, L]
            return self.rotary(x, positions[:, None, :])
        pos = positions.reshape(1, 1, -1).expand(
            3, 1, -1
        )  # text: one position per axis
        return self.rotary(x, pos)

    def _qkv(
        self, h: Tensor, positions: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """``h [L, hidden]`` (normed) -> ``q, k, v [1, heads, L, d]``, ``gate [L, q_dim]``."""
        attn = self.layer.self_attn
        d = attn.head_dim
        q, gate = torch.chunk(
            attn.q_proj(h).view(-1, attn.config.num_attention_heads, 2 * d), 2, dim=-1
        )
        q = attn.q_norm(q).transpose(0, 1)[None]
        k = attn.k_norm(attn.k_proj(h).view(-1, attn.config.num_key_value_heads, d))
        k = k.transpose(0, 1)[None]
        v = (
            attn.v_proj(h)
            .view(-1, attn.config.num_key_value_heads, d)
            .transpose(0, 1)[None]
        )
        cos, sin = self._rope(h, positions)
        q, k = self._apply_rotary(q, k, cos, sin)
        return q, k, v, gate.reshape(h.shape[0], -1)

    def _lagged(
        self,
        anchor_rows: Tensor,
        kc: Tensor,
        vc: Tensor,
        anchors: Tensor,
        documents: Tensor,
        block_positions: Tensor,
        read_window: int = 0,
    ) -> Tensor:
        """The lag group's output ``[N * C, hidden]``: one query per head from
        the anchor row (whose token is known) over the context keys; block row
        ``b`` reads the values ``b`` positions after the matched keys."""
        n, c = block_positions.shape
        d = self.layer.self_attn.head_dim
        q = self.lag_norm(self.lag_q(anchor_rows).view(n, self.lag_heads, d))
        cos, sin = self._rope(anchor_rows, block_positions[:, 0])
        q = q.transpose(0, 1)[None]
        q, _ = self._apply_rotary(q, q, cos, sin)
        read = lagged_read(
            q[0].transpose(0, 1),
            kc[0],
            vc[0],
            anchors,
            documents,
            c,
            self.lag_topk,
            self.layer.self_attn.scaling,
            window=read_window,
        )
        return self.lag_o(read.reshape(n * c, -1).to(self.lag_o.weight.dtype))

    def _context_kv(self, context: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
        h = self.layer.input_layernorm(context)
        attn = self.layer.self_attn
        d, heads = attn.head_dim, attn.config.num_key_value_heads
        k = attn.k_norm(attn.k_proj(h).view(-1, heads, d))
        k = k.transpose(0, 1)[None]
        v = attn.v_proj(h).view(-1, heads, d).transpose(0, 1)[None]
        cos, sin = self._rope(h, positions)
        _, k = self._apply_rotary(k, k, cos, sin)
        return k, v

    def context_values(self, rows: Tensor) -> Tensor:
        """``v [L, kv_heads, d]`` of context rows from the layer's inputs there
        (``rows [L, hidden]``): the values ``_context_kv`` reads, rows of the KV
        cache (a head pointer's read)."""
        attn = self.layer.self_attn
        norm, v_proj = self.layer.input_layernorm, attn.v_proj
        heads = attn.config.num_key_value_heads
        return v_proj(norm(rows)).view(-1, heads, attn.head_dim)

    def forward(
        self,
        x: Tensor,
        context: Tensor,
        anchors: Tensor,
        documents: Tensor,
        context_positions: Tensor,
        block_positions: Tensor,
        *,
        read_window: int = 0,
        context_rows: Tensor | None = None,
    ) -> Tensor:
        """``x [N, C, hidden]`` block inputs; ``context [T, hidden]`` the layer's
        inputs at every context row; ``anchors [N]``; ``documents [T]``;
        positions ``[T]`` or ``[3, T]`` and ``[N, C]``. Offline context selection
        affects both attention and the successor read, never the block itself."""
        if context_rows is not None:
            # Stable compaction: keep the keys' original rotary coordinates, but
            # count successors and prefix lengths in the retained row order.
            anchors = torch.searchsorted(context_rows, anchors)
            context = context[context_rows]
            documents = documents[context_rows]
            context_positions = context_positions[..., context_rows]
        n, c, hidden = x.shape
        lay = self.layer
        h = x.reshape(n * c, hidden) + self._attend(
            x,
            context,
            anchors,
            documents,
            context_positions,
            block_positions,
            read_window,
        )
        h = h + lay.mlp(lay.post_attention_layernorm(h))
        return h.view(n, c, hidden)

    def _attend(
        self,
        x: Tensor,
        context: Tensor,
        anchors: Tensor,
        documents: Tensor,
        context_positions: Tensor,
        block_positions: Tensor,
        read_window: int = 0,
    ) -> Tensor:
        """The attention's (and lag group's) residual increment ``[N * C, hidden]``."""
        window = read_window or self.window  # self.window alone does not limit lag.
        n, c, hidden = x.shape
        t = context.shape[0]
        lay = self.layer
        hb = lay.input_layernorm(x.reshape(n * c, hidden))
        qb, kb, vb, gate = self._qkv(hb, block_positions.reshape(-1))
        kc, vc = self._context_kv(context, context_positions)
        bidirectional = self.bidirectional
        scale = lay.self_attn.scaling
        # Inductor may have no valid 256-wide FlexAttention kernel below
        # one 128-token tile. Bound the dense path by the smaller axis.
        if x.is_cuda and n * c >= 128 and t >= 128:
            args = (qb, kc, vc, kb, vb, anchors, documents, n)
            if self.compiled_attention and not torch.compiler.is_compiling():
                out = compiled_context_block_flex(c, bidirectional, scale, window)(
                    *args
                )
            else:
                out = context_block_flex(*args, c, bidirectional, scale, window)
        else:  # flex attention has no CPU backward
            anchor_doc = documents[anchors]

            def allowed(q: Tensor, kv: Tensor) -> Tensor:
                blk = q // c
                ctx = (
                    (kv < t)
                    & (kv < anchors[blk])
                    & (documents[kv.clamp(max=t - 1)] == anchor_doc[blk])
                )
                if window > 0:
                    ctx = ctx & (kv >= anchors[blk] - window)
                own = kv - t
                block = (kv >= t) & (own // c == blk)
                return ctx | (block if bidirectional else block & (own % c <= q % c))

            k = torch.cat([kc, kb], dim=2)
            v = torch.cat([vc, vb], dim=2)
            q_idx = torch.arange(n * c, device=x.device)[:, None]
            kv_idx = torch.arange(t + n * c, device=x.device)[None]
            out = F.scaled_dot_product_attention(
                qb, k, v, attn_mask=allowed(q_idx, kv_idx), scale=scale, enable_gqa=True
            )
        out = out[0].transpose(0, 1).reshape(n * c, -1) * torch.sigmoid(gate)
        increment = lay.self_attn.o_proj(out)
        if self.lag_heads:
            increment = increment + self._lagged(
                hb.view(n, c, hidden)[:, 0],
                kc,
                vc,
                anchors,
                documents,
                block_positions,
                read_window,
            )
        return increment
