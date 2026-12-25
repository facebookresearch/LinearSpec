# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Paged DFlash attention over the committed draft KV plus the current block."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch import nn, Tensor

from . import fast_kernels as fk
from .fast_dflash import (
    _attn_combine_kernel,
    _LOG2E,
    _qkv_prep_kernel,
    FastDFlashDraft,
    qkv_config_for,
)


@triton.jit
def _masked_step(q, k, v, m, lsum, acc, ok, qk_scale):
    """A flash-attention tile update with a per-(row, key) mask ``ok``
    (scores in the log2 domain); rows without a valid key keep their state."""
    s = tl.dot(q, tl.trans(k))
    s = tl.where(ok, s, float("-inf"))
    m_new = tl.maximum(m, tl.max(s, axis=1) * qk_scale)
    m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
    p = tl.exp2(s * qk_scale - m_use[:, None])
    alpha = tl.exp2(m - m_use)
    lsum = lsum * alpha + tl.sum(p, axis=1)
    acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
    return m_new, lsum, acc


@triton.jit
def _paged_dflash_attn_kernel(
    Q,
    KP,
    VP,
    pool_row,
    pool_head,
    KB,
    VB,
    blk_head,
    blk_row,
    LOC,
    TLEN,
    window,
    PM,
    PL,
    PO,
    qk_scale,
    HKV: tl.constexpr,
    G: tl.constexpr,
    C: tl.constexpr,
    D: tl.constexpr,
    BN: tl.constexpr,
    NSPLIT: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    """Program (KV head, split): the ``G * C`` query rows of the KV head's
    query heads (row ``r``: head ``kvh * G + r // C``, block row ``r % C``)
    over keys ``[start, T)`` of the context (pool rows ``LOC[key]``) and the
    block's ``C`` keys (``KB``), split into ``NSPLIT`` chunks of the
    ``T - start + C`` keys; flash-decoding partials as ``_dflash_attn_kernel``
    (PM log2-domain max, PL sum, PO fp32 unnormalized)."""
    kvh = tl.program_id(0)
    split = tl.program_id(1)
    T = tl.load(TLEN)
    start_key = tl.maximum(T - window, 0)
    n_ctx = T - start_key
    total = n_ctx + C
    chunk = tl.cdiv(tl.cdiv(total, NSPLIT), BN) * BN
    lo = split * chunk
    hi = tl.minimum(lo + chunk, total)
    R: tl.constexpr = G * C
    rows = tl.arange(0, R)
    cols = tl.arange(0, D)
    brow = rows % C
    q = tl.load(Q + (kvh * R + rows)[:, None] * D + cols[None, :])
    m = tl.full((R,), float("-inf"), tl.float32)
    lsum = tl.zeros((R,), dtype=tl.float32)
    acc = tl.zeros((R, D), dtype=tl.float32)
    for kb in tl.range(lo, hi, BN):
        idx = kb + tl.arange(0, BN)  # 0 .. n_ctx - 1: context, then block keys
        live = idx < hi
        ctx = live & (idx < n_ctx)
        own = live & (idx >= n_ctx)
        loc = tl.load(LOC + start_key + idx, mask=ctx, other=0).to(tl.int64)
        k = tl.load(
            KP + loc[:, None] * pool_row + kvh * pool_head + cols[None, :],
            mask=ctx[:, None],
            other=0.0,
        ) + tl.load(
            KB + kvh * blk_head + (idx - n_ctx)[:, None] * blk_row + cols[None, :],
            mask=own[:, None],
            other=0.0,
        )
        v = tl.load(
            VP + loc[:, None] * pool_row + kvh * pool_head + cols[None, :],
            mask=ctx[:, None],
            other=0.0,
        ) + tl.load(
            VB + kvh * blk_head + (idx - n_ctx)[:, None] * blk_row + cols[None, :],
            mask=own[:, None],
            other=0.0,
        )
        # block row r sees context positions >= T + r - window (SGLang's extend
        # kernel: q_pos <= k_pos + window_left)
        in_win = ctx[None, :] & (
            (start_key + idx)[None, :] >= (T - window + brow)[:, None]
        )
        if CAUSAL:  # block key j is seen by block rows >= j
            ok = in_win | (own[None, :] & ((idx - n_ctx)[None, :] <= brow[:, None]))
        else:
            ok = in_win | own[None, :]
        m, lsum, acc = _masked_step(q, k, v, m, lsum, acc, ok, qk_scale)
    out = (kvh * NSPLIT + split) * R + rows
    tl.store(PM + out, m)
    tl.store(PL + out, lsum)
    tl.store(PO + out[:, None] * D + cols[None, :], acc)


def paged_block_attention(
    qkv: Tensor,
    cos: Tensor,
    sin: Tensor,
    q_norm_w: Tensor,
    k_norm_w: Tensor,
    k_pool: Tensor,
    v_pool: Tensor,
    k_blk: Tensor,
    v_blk: Tensor,
    loc: Tensor,
    t_len: Tensor,
    window: int,
    *,
    heads: int,
    kv_heads: int,
    eps: float,
    scale: float,
    causal: bool,
    nsplit: int = 32,
    bn: int = 64,
) -> Tensor:
    """One DFlash layer's attention at batch 1 over a paged context ->
    ``[C, H*d]`` bf16 (``o_proj``'s input). ``qkv [C, (H + 2 Hkv) d]`` (bf16
    or fp32 split-K partials ``[S, C, ..]``); ``k_pool, v_pool [N, Hkv, d]``;
    ``k_blk, v_blk [1, Hkv, C, d]`` receive the block's keys / values;
    ``loc`` int32 pool rows by position; ``t_len [1]`` int32 ``T``;
    ``window``: SGLang's ``window_left``, block row r reads context positions
    ``[T + r - window, T)`` (a huge value: all)."""
    ns = qkv.shape[0] if qkv.dim() == 3 else 1
    c = qkv.shape[-2]
    d = k_pool.shape[-1]
    g = heads // kv_heads
    dev = qkv.device
    assert k_pool.stride() == v_pool.stride() and k_pool.stride(2) == 1
    assert k_blk.is_contiguous() and v_blk.is_contiguous()
    q = torch.empty(kv_heads, g * c, d, device=dev, dtype=torch.bfloat16)
    _qkv_prep_kernel[(heads + 2 * kv_heads,)](
        qkv,
        qkv.stride(-2),
        qkv.stride(0) if ns > 1 else 0,
        q_norm_w,
        k_norm_w,
        cos,
        sin,
        q,
        k_blk,
        v_blk,
        k_blk.stride(1),
        k_blk.stride(2),
        0,
        eps,
        H=heads,
        HKV=kv_heads,
        D=d,
        C=c,
        NS=ns,
        num_warps=4,
    )
    pm = torch.empty(kv_heads, nsplit, g * c, device=dev, dtype=torch.float32)
    pl = torch.empty_like(pm)
    po = torch.empty(kv_heads, nsplit, g * c, d, device=dev, dtype=torch.float32)
    _paged_dflash_attn_kernel[(kv_heads, nsplit)](
        q,
        k_pool,
        v_pool,
        k_pool.stride(0),
        k_pool.stride(1),
        k_blk,
        v_blk,
        k_blk.stride(1),
        k_blk.stride(2),
        loc,
        t_len,
        window,
        pm,
        pl,
        po,
        scale * _LOG2E,
        HKV=kv_heads,
        G=g,
        C=c,
        D=d,
        BN=bn,
        NSPLIT=nsplit,
        CAUSAL=causal,
        num_warps=4,
        num_stages=2,
    )
    out = torch.empty(c, heads * d, device=dev, dtype=torch.bfloat16)
    _attn_combine_kernel[(c, heads)](
        pm,
        pl,
        po,
        out,
        out.stride(0),
        D=d,
        G=g,
        C=c,
        NSPLIT=nsplit,
        SPLITS=nsplit,
        PO_BF16=False,
        num_warps=4,
    )
    return out


class _SGLayer:
    """An SGLang ``DFlashDecoderLayer``'s weights as packed
    projections (SGLang already packs q/k/v and gate/up), its attention window and
    causality."""

    def __init__(self, layer: nn.Module) -> None:
        sa = layer.self_attn
        if (
            getattr(sa, "v_scale", None) is not None
            or sa.attention_sink_bias is not None
        ):
            raise NotImplementedError("fused DFlash: no value scale / attention sinks")
        if layer.attention_conv is not None or layer.mlp_conv is not None:
            raise NotImplementedError("fused DFlash: no grouped convolutions")
        if sa.k_norm.variance_epsilon != sa.q_norm.variance_epsilon:
            raise NotImplementedError("fused DFlash: one eps for the q/k norms")
        self.in_w = layer.input_layernorm.weight
        self.in_eps = layer.input_layernorm.variance_epsilon
        self.qkv = sa.qkv_proj.weight
        self.q_norm_w, self.k_norm_w = sa.q_norm.weight, sa.k_norm.weight
        self.qk_eps = sa.q_norm.variance_epsilon
        self.o_w = sa.o_proj.weight
        self.post_w = layer.post_attention_layernorm.weight
        self.post_eps = layer.post_attention_layernorm.variance_epsilon
        self.gate_up = layer.mlp.gate_up_proj.weight
        self.down_w = layer.mlp.down_proj.weight
        self.layer_id = int(sa.attn.layer_id)
        w = int(sa.sliding_window_size)
        self.window = w if w > 0 else 1 << 30
        self.causal = sa.attn_type.name == "DECODER"


def _sglang_init(
    self: FastDFlashDraft, model: nn.Module, embed: Tensor, lm_w: Tensor
) -> None:
    """``FastDFlashDraft.__init__`` from an SGLang ``DFlashDraftModel``."""
    sa = model.layers[0].self_attn
    rotary = sa.rotary_emb
    if type(rotary).__name__ != "RotaryEmbedding" or not rotary.is_neox_style:
        raise NotImplementedError("fused DFlash: default neox RoPE")
    if rotary.rotary_dim != sa.head_dim:
        raise NotImplementedError("fused DFlash: RoPE over the whole head")
    self.head_dim = sa.head_dim
    self.heads, self.kv_heads = sa.num_heads, sa.num_kv_heads
    d = self.head_dim
    self.inv_freq = (
        1.0 / (rotary.base ** (torch.arange(0, d, 2, dtype=torch.float) / d))
    ).to(device=embed.device)
    self.scale = 1.0 / math.sqrt(d)
    self.layers = [_SGLayer(layer) for layer in model.layers]
    self.norm_w, self.norm_eps = model.norm.weight, model.norm.variance_epsilon
    self.embed = embed
    self.prep, self.po_bf16 = "kernel", False
    self.qkv_config = qkv_config_for(self.layers[0].qkv)
    self.lm_w, self.vocab = lm_w, None


class FastPagedDFlash:
    def __init__(
        self,
        model: nn.Module,
        embed: Tensor,
        lm_w: Tensor,
        nsplit: int = 32,
    ) -> None:
        fd = FastDFlashDraft.__new__(FastDFlashDraft)
        _sglang_init(fd, model, embed, lm_w)
        self.fd, self.nsplit = fd, nsplit
        c = int(model.block_size)
        dev = embed.device
        self.k_blk = [
            torch.zeros(
                1, fd.kv_heads, c, fd.head_dim, device=dev, dtype=torch.bfloat16
            )
            for _ in fd.layers
        ]
        self.v_blk = [torch.zeros_like(t) for t in self.k_blk]

    @torch.inference_mode()
    def trunk(
        self,
        token_ids: Tensor,
        positions: Tensor,
        k_pools: list[Tensor],
        v_pools: list[Tensor],
        loc: Tensor,
        t_len: Tensor,
    ) -> tuple[Tensor, Tensor]:
        fd = self.fd
        x, h, cos, sin = fd.embed_stage(token_ids, positions)
        pending = None
        for i, lay in enumerate(fd.layers):
            if h is None:
                h, x = fk.rms_norm(
                    pending, lay.in_w, lay.in_eps, round_first=True, residual=x
                )
            cfg = fd.qkv_config
            qkv = fk.linear(h, lay.qkv, split=cfg[2] > 1, config=cfg)
            o = paged_block_attention(
                qkv,
                cos,
                sin,
                lay.q_norm_w,
                lay.k_norm_w,
                k_pools[i],
                v_pools[i],
                self.k_blk[i],
                self.v_blk[i],
                loc,
                t_len,
                lay.window,
                heads=fd.heads,
                kv_heads=fd.kv_heads,
                eps=lay.qk_eps,
                scale=fd.scale,
                causal=lay.causal,
                nsplit=self.nsplit,
            )
            h = None
            x, pending = fd.mlp_stage(i, x, fk.linear(o, lay.o_w, split=True))
        return x, pending

    @torch.inference_mode()
    def __call__(
        self,
        token_ids: Tensor,
        positions: Tensor,
        k_pools: list[Tensor],
        v_pools: list[Tensor],
        loc: Tensor,
        t_len: Tensor,
    ) -> Tensor:
        fd = self.fd
        x, pending = self.trunk(token_ids, positions, k_pools, v_pools, loc, t_len)
        _, _, drafts = fd.head_stage(x, pending)
        return drafts[1:]
