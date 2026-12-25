# Copyright (c) Meta Platforms, Inc. and affiliates.

"""The rank-256 entry lift and four target layer copies. Fused serving only.
The residual stream carries the preceding split-K partials into the next norm."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F
import triton
from torch import Tensor

from ..models import target_top
from ..models.gdn_draft_layer import DraftGDNDecoderLayer
from . import fast_kernels as fk

_MIXER_PROJECTIONS = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")
_MLP_PROJECTIONS = ("gate_proj", "up_proj")
_ATTN_PROJECTIONS = (
    "layer.self_attn.q_proj",
    "layer.self_attn.k_proj",
    "layer.self_attn.v_proj",
    "lag_q",
)


def _packed(module: torch.nn.Module, names: tuple[str, ...]) -> Tensor:
    """Pack once before graph capture; the projections retain views, not copies."""
    weights = [module.get_submodule(name).weight for name in names]
    with torch.no_grad():
        packed = torch.cat(weights)
        for weight, view in zip(
            weights, packed.split([w.shape[0] for w in weights]), strict=True
        ):
            weight.data = view
    return packed


class _GDN:
    """One draft GDN decoder layer's weights for the fused kernels."""

    def __init__(self, layer: DraftGDNDecoderLayer) -> None:
        s = layer.spec
        m = layer.mixer
        self.spec = s
        self.in_w, self.in_eps = layer.input_layernorm.weight, layer.input_layernorm.eps
        self.post_w = layer.post_attention_layernorm.weight
        self.post_eps = layer.post_attention_layernorm.eps
        self.proj = _packed(m, _MIXER_PROJECTIONS)
        self.conv_w, self.a_log, self.dt_bias = m.conv1d, m.a_log, m.dt_bias
        self.norm_w, self.out_w = m.norm, m.out_proj.weight
        self.gate_up = _packed(layer, _MLP_PROJECTIONS)
        self.down_w = layer.down_proj.weight

    def core(self, proj: Tensor, hist: Tensor, state: Tensor) -> Tensor:
        s = self.spec
        out = torch.empty(
            proj.shape[0],
            s.num_v_heads * s.head_v_dim,
            device=proj.device,
            dtype=torch.bfloat16,
        )
        return fk.gdn_core(
            hist,
            proj,
            self.conv_w,
            self.a_log,
            self.dt_bias,
            state,
            self.norm_w,
            out,
            num_k_heads=s.num_k_heads,
            num_v_heads=s.num_v_heads,
            head_k_dim=s.head_k_dim,
            head_v_dim=s.head_v_dim,
            eps=s.rms_eps,
            projection=None,
        )

    def mlp_down(self, h: Tensor) -> Tensor:
        """The MLP's ``down_proj`` output as split-K partials (for ``rms_norm``)."""
        return fk.linear(fk.linear(h, self.gate_up, glu=True), self.down_w, split=True)


BLOCK = 16


def pointer_split(bucket: int) -> tuple[int, int]:
    """``attention_pointer``'s default chunk at the bucket's longest context
    and the splits covering it."""
    total = bucket + BLOCK
    chunk = max(128, triton.next_power_of_2(triton.cdiv(total, 32) + 1) // 2)
    return chunk, triton.cdiv(total, chunk)


def _paged_attn(self: Any, h: Any, x: Tensor, down: Any, k: Any, v: Any, pos: Tensor):
    """The fused pass's attention copy (A23 / A31) on SGLang's paged KV (``k`` = the
    layer's ``PagedKV``, else the copy's own ``h.paged``, else the pass's ``paged``)."""
    from . import sglang_gdn_kernels as pk

    t_ptr, chunk, nsplit = self.dev
    paged = k if k is not None else getattr(h, "paged", None) or self.paged
    if down is None:
        hb = fk.rms_norm(x, h.attn_in_w, h.attn_in_eps, offset=True)
    else:
        hb, x = fk.rms_norm(down, h.attn_in_w, h.attn_in_eps, offset=True, residual=x)
    qkv = fk.linear(hb, h.qkv)
    q, lag = pk.paged_attn_prep(
        qkv,
        h.q_norm_w,
        h.k_norm_w,
        h.lag_norm_w,
        h.inv_freq,
        pos,
        paged,
        t_ptr,
        heads=h.heads,
        kv_heads=h.kv_heads,
        lag_heads=h.lag_heads,
        head_dim=h.head_dim,
        eps=h.qk_eps,
        lag_eps=h.lag_eps,
    )
    if h.lag_heads == h.kv_heads:
        o_in = pk.paged_attention_pointer(
            q,
            lag,
            paged,
            t_ptr,
            qkv,
            topk=h.lag_topk,
            scale=h.scale,
            chunk=chunk,
            nsplit=nsplit,
        )
    else:  # several copy-pointer heads per KV head (the 2B: 4 over 2); all G query heads per program
        from . import grouped_attention

        o_in = grouped_attention.paged_attention_pointer_grp(
            q,
            lag,
            paged,
            t_ptr,
            qkv,
            topk=h.lag_topk,
            scale=h.scale,
            chunk=chunk,
            nsplit=nsplit,
            g2=h.heads // h.kv_heads,
        )
    hh, x = fk.rms_norm(
        fk.linear(o_in, h.o_w, split=True),
        h.attn_post_w,
        h.attn_post_eps,
        offset=True,
        residual=x,
    )
    act = fk.linear(hh, h.attn_gate_up, glu=True)
    return x, fk.linear(act, h.attn_down_w, split=True)


class LiftPass:
    """Read the anchor and previous committed KV/conv rows, then run the inherited layers."""

    attn = _paged_attn

    def __init__(self, model: Any) -> None:
        cfg = model.config
        if (
            cfg.conv_history != "target"
            or cfg.state_layer_map
            or cfg.top_lift_mode != "replace"
            or model.top_lift_enc is None
        ):
            raise ValueError(
                "expected a no-entry-layer target-convolution drafter with a replace-mode lift"
            )
        if (
            cfg.top_estimate != "normed"
            or cfg.sample_from_anchor
            or cfg.block_size != BLOCK
        ):
            raise ValueError("expected a normed, anchor-first block of 16")
        self.top = []
        for m, mod in zip(cfg.top_layers, model.top, strict=True):
            if isinstance(mod, target_top.GDNContinuation):
                self.top.append(("gdn", m, _GDN(mod.layer)))
            else:
                if not mod.lag_heads or mod.bidirectional:
                    raise ValueError("expected causal copy attention with lag heads")
                h = SimpleNamespace()
                self._attn(h, mod)
                self.top.append(("attn", m, h))
        self.verifier_w = model.verifier_norm.weight
        self.verifier_eps = model.verifier_norm.eps
        self.lm_w = model.verifier_lm_head.weight
        self.vocab = None
        self.model = model
        self.kv = list(cfg.top_lift_kv)
        self.conv = list(cfg.top_lift_conv)
        self.mx = model.top_lift_mx.float()
        self.sx = model.top_lift_sx.float()
        self.rows = cfg.block_size

    @staticmethod
    def _attn(self, attn: target_top.AttentionContinuation) -> None:
        lay, sa = attn.layer, attn.layer.self_attn
        self.attn_in_w = lay.input_layernorm.weight
        self.attn_in_eps = lay.input_layernorm.eps
        self.qkv = _packed(attn, _ATTN_PROJECTIONS)
        self.q_norm_w, self.k_norm_w = sa.q_norm.weight, sa.k_norm.weight
        self.qk_eps = sa.q_norm.eps
        self.lag_norm_w, self.lag_eps = attn.lag_norm.weight, attn.lag_norm.eps
        rotary = attn.rotary
        if rotary.attention_scaling != 1.0 or rotary.rope_type != "default":
            raise NotImplementedError("fused pass: default RoPE")
        self.inv_freq = rotary.inv_freq.float().contiguous()
        self.heads, self.kv_heads = (
            sa.config.num_attention_heads,
            sa.config.num_key_value_heads,
        )
        self.head_dim, self.scale = sa.head_dim, sa.scaling
        self.lag_heads, self.lag_topk = attn.lag_heads, attn.lag_topk
        if self.lag_heads % self.kv_heads != 0:
            raise NotImplementedError(
                "fused pass: lag heads must be a multiple of KV heads"
            )
        with torch.no_grad():
            self.o_w = torch.cat(
                [sa.o_proj.weight, attn.lag_o.weight], dim=1
            ).contiguous()
        self.attn_post_w = lay.post_attention_layernorm.weight
        self.attn_post_eps = lay.post_attention_layernorm.eps
        self.attn_gate_up = _packed(lay.mlp, _MLP_PROJECTIONS)
        self.attn_down_w = lay.mlp.down_proj.weight

    def lift_kv(
        self,
        anchor: Tensor,
        kv_parts: list[Tensor],
        conv_last: dict[int, Tensor],
    ) -> Tensor:
        """Project a block from the K/V parts (``[1, Hkv * D]`` fp32 each,
        in ``self.kv`` order, key then value; keys pre-RoPE, post k-norm)."""
        m_ = self.model
        parts = [m_.embed_tokens.weight.index_select(0, anchor).float()]
        parts += kv_parts
        parts += [conv_last[m].float()[None] for m in self.conv]
        z = ((torch.cat(parts, -1) - self.mx) / self.sx).to(
            m_.top_lift_enc.weight.dtype
        )
        x = F.linear(
            F.linear(z, m_.top_lift_enc.weight),
            m_.top_lift_dec.weight,
            m_.top_lift_dec.bias,
        )
        return x.view(self.rows, -1).to(torch.bfloat16)

    @torch.inference_mode()
    def __call__(
        self, x: Tensor, states, histories, kv, block_positions, argmax: bool = True
    ):
        down = None
        for kind, m, g in self.top:
            if kind == "attn":
                k, v = kv[m]
                x, down = self.attn(g, x, down, k, v, block_positions)
                continue
            if down is None:
                h = fk.rms_norm(x, g.in_w, g.in_eps)
            else:
                h, x = fk.rms_norm(down, g.in_w, g.in_eps, residual=x)
            core = g.core(fk.linear(h, g.proj), histories[m][0], states[m][0])
            h, x = fk.rms_norm(
                fk.linear(core, g.out_w, split=True), g.post_w, g.post_eps, residual=x
            )
            down = g.mlp_down(h)
        return self.head_stage(x, down, argmax)

    def head_stage(
        self, x: Tensor, down: Tensor, argmax: bool = True
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """The target's final norm (slot j reads row j - 1) and LM head, and
        the argmax (token ids, also with ``vocab``)."""
        hidden, _ = fk.rms_norm(
            down, self.verifier_w, self.verifier_eps, offset=True, residual=x, shift=1
        )
        if not argmax:
            # The torch head does its own argmax after the pointer update. Avoid
            # the A100-tuned wide Triton tile on devices with less shared memory.
            return hidden[None], F.linear(hidden, self.lm_w)[None], None
        logits, drafts = fk.linear_argmax(hidden, self.lm_w, self.vocab)
        return hidden[None], logits[None], drafts[None]
