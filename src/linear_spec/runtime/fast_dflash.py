# Copyright (c) Meta Platforms, Inc. and affiliates.

"""DFlash primitives: QKV, rotary embedding, split attention and the residual/MLP epilogue."""

from __future__ import annotations

import torch
import triton
from torch import Tensor
import triton.language as tl
from triton.language.extra import libdevice

from . import fast_kernels as fk
from .fast_kernels import _round_bf16

_LOG2E = 1.4426950408889634

QKV_CONFIG: tuple[int, int, int, int, int] = (64, 128, 1, 4, 3)
QKV_CONFIGS: dict[tuple[int, int], tuple[int, int, int, int, int]] = {}


def qkv_config_for(qkv: Tensor) -> tuple[int, int, int, int, int]:
    return QKV_CONFIGS.get((int(qkv.shape[0]), int(qkv.shape[1])), QKV_CONFIG)


@triton.jit
def _embed_norm_rope_kernel(
    IDS,
    EMB,
    emb_stride,
    W,
    X_OUT,
    H_OUT,
    POS,
    INV_FREQ,
    COS,
    SIN,
    eps,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    HD: tl.constexpr,
):
    """Row ``r``: ``x = EMB[IDS[r]]``, ``h = Qwen3RMSNorm(x)`` (weight ``W``)
    and the rotary table row at ``POS[r]`` (cos / sin of ``pos * inv_freq``
    over ``cat(freqs, freqs)``, rounded to bf16 as the rotary module returns
    them)."""
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    tok = tl.load(IDS + row)
    x = tl.load(EMB + tok * emb_stride + cols, mask=mask, other=0.0)
    tl.store(X_OUT + row * D + cols, x, mask=mask)
    xf = x.to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(xf * xf, axis=0) / D + eps)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    h = _round_bf16(xf * rstd) * w
    tl.store(H_OUT + row * D + cols, h.to(tl.bfloat16), mask=mask)
    half: tl.constexpr = HD // 2
    dcols = tl.arange(0, HD)
    pos = tl.load(POS + row).to(tl.float32)
    freq = pos * tl.load(INV_FREQ + (dcols % half))
    tl.store(COS + row * HD + dcols, libdevice.cos(freq).to(tl.bfloat16))
    tl.store(SIN + row * HD + dcols, libdevice.sin(freq).to(tl.bfloat16))


@triton.jit
def _load_proj(P, offs, split_stride, NS: tl.constexpr):
    """Rows of the q/k/v GEMM's output: bf16, or the sum of ``NS`` fp32
    split-K partials rounded to bf16 (the GEMM output the modules round)."""
    x = tl.load(P + offs).to(tl.float32)
    if NS > 1:
        for s in tl.static_range(1, NS):
            x += tl.load(P + s * split_stride + offs)
        x = _round_bf16(x)
    return x


@triton.jit
def _qk_norm_rope(
    P,
    offs,
    split_stride,
    W,
    COS,
    SIN,
    trow,
    cols,
    eps,
    NS: tl.constexpr,
    D: tl.constexpr,
):
    """Qwen3RMSNorm of head rows (``P + offs``, ``[N, D]``) then RoPE
    (rotate_half) from the bf16 table rows ``trow``; every step rounded to
    bf16 as the modules' bf16 ops round it."""
    half: tl.constexpr = D // 2
    partner = tl.where(cols < half, cols + half, cols - half)
    x = _load_proj(P, offs + cols[None, :], split_stride, NS)
    xp = _load_proj(P, offs + partner[None, :], split_stride, NS)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / D + eps)
    w = tl.load(W + cols).to(tl.float32)
    wp = tl.load(W + partner).to(tl.float32)
    y = _round_bf16(_round_bf16(x * rstd[:, None]) * w[None, :])
    yp = _round_bf16(_round_bf16(xp * rstd[:, None]) * wp[None, :])
    cos = tl.load(COS + trow[:, None] * D + cols[None, :]).to(tl.float32)
    sin = tl.load(SIN + trow[:, None] * D + cols[None, :]).to(tl.float32)
    rot = tl.where(cols[None, :] < half, -yp, yp)
    return _round_bf16(_round_bf16(y * cos) + _round_bf16(rot * sin))


@triton.jit
def _attn_combine_kernel(
    PM,
    PL,
    PO,
    OUT,
    out_stride,
    D: tl.constexpr,
    G: tl.constexpr,
    C: tl.constexpr,
    NSPLIT: tl.constexpr,
    SPLITS: tl.constexpr,
    PO_BF16: tl.constexpr,
):
    """Programs ``(row, head)``: the split-KV partials of one query head's
    row combined -> the bf16 attention output in ``OUT [C, H*D]``
    (``o_proj``'s input)."""
    row = tl.program_id(0)
    head = tl.program_id(1)
    cols = tl.arange(0, D)
    kvh = head // G
    r = (head % G) * C + row
    sp = tl.arange(0, SPLITS)
    live = sp < NSPLIT
    at = (kvh * NSPLIT + sp) * (G * C) + r
    ms = tl.load(PM + at, mask=live, other=float("-inf"))
    ls = tl.load(PL + at, mask=live, other=0.0)
    top = tl.max(ms, axis=0)
    wts = tl.where(live, tl.exp2(ms - top), 0.0)
    part = tl.load(
        PO + at[:, None] * D + cols[None, :], mask=live[:, None], other=0.0
    ).to(tl.float32)
    if PO_BF16:
        wts = wts * ls
        att = tl.sum(wts[:, None] * part, axis=0) / tl.sum(wts, axis=0)
    else:
        att = tl.sum(wts[:, None] * part, axis=0) / tl.sum(wts * ls, axis=0)
    tl.store(OUT + row * out_stride + head * D + cols, att.to(tl.bfloat16))


@triton.jit
def _qkv_prep_kernel(
    QKV,
    qkv_stride,
    qkv_split_stride,
    QN_W,
    KN_W,
    COS,
    SIN,
    Q_OUT,
    K_CACHE,
    V_CACHE,
    cache_head_stride,
    cache_row_stride,
    context,
    eps,
    H: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    C: tl.constexpr,
    NS: tl.constexpr,
):
    """Programs (head): the q heads' norm + RoPE into ``Q_OUT [Hkv, G * C,
    D]`` (the attention kernel's row order), the block's normed, rotated keys
    and its values into the cache rows ``context ..``."""
    head = tl.program_id(0)
    G: tl.constexpr = H // HKV
    rows = tl.arange(0, C)
    cols = tl.arange(0, D)
    if head < H + HKV:
        is_q = head < H
        w = QN_W if is_q else KN_W
        y = _qk_norm_rope(
            QKV,
            rows[:, None] * qkv_stride + head * D,
            qkv_split_stride,
            w,
            COS,
            SIN,
            rows,
            cols,
            eps,
            NS,
            D,
        ).to(tl.bfloat16)
        if is_q:
            dst = Q_OUT + ((head // G) * G * C + (head % G) * C + rows)[:, None] * D
            tl.store(dst + cols[None, :], y)
        else:
            kv = head - H
            dst = (
                K_CACHE
                + kv * cache_head_stride
                + (context + rows)[:, None] * cache_row_stride
            )
            tl.store(dst + cols[None, :], y)
    else:
        kv = head - H - HKV
        val = _load_proj(
            QKV,
            rows[:, None] * qkv_stride + head * D + cols[None, :],
            qkv_split_stride,
            NS,
        )
        dst = (
            V_CACHE
            + kv * cache_head_stride
            + (context + rows)[:, None] * cache_row_stride
        )
        tl.store(dst + cols[None, :], val.to(tl.bfloat16))


# --------------------------------------------------------------- wrappers


def embed_norm_rope(
    ids: Tensor,
    embedding: Tensor,
    norm_w: Tensor,
    eps: float,
    positions: Tensor,
    inv_freq: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """``(x, h, cos, sin)``: block embeddings ``x [C, H]``, layer 0's input
    norm ``h``, rotary tables ``[C, d]`` (bf16) at ``positions [C]``."""
    c, d = ids.shape[0], embedding.shape[1]
    hd = 2 * inv_freq.shape[0]
    dev = ids.device
    x = torch.empty(c, d, device=dev, dtype=torch.bfloat16)
    h = torch.empty_like(x)
    cos = torch.empty(c, hd, device=dev, dtype=torch.bfloat16)
    sin = torch.empty_like(cos)
    _embed_norm_rope_kernel[(c,)](
        ids,
        embedding,
        embedding.stride(0),
        norm_w,
        x,
        h,
        positions,
        inv_freq,
        cos,
        sin,
        eps,
        D=d,
        BLOCK=triton.next_power_of_2(d),
        HD=hd,
        num_warps=8,
    )
    return x, h, cos, sin


class FastDFlashDraft:
    def embed_stage(
        self, token_ids: Tensor, positions: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Block embeddings, layer 0's input norm and the rotary tables."""
        lay = self.layers[0]
        return embed_norm_rope(
            token_ids, self.embed, lay.in_w, lay.in_eps, positions, self.inv_freq
        )

    def mlp_stage(self, i: int, x: Tensor, o_part: Tensor) -> tuple[Tensor, Tensor]:
        """Layer i's post-attention norm (adds ``o_proj``'s partials to the
        residual) and MLP -> ``(x, down_proj partials)``."""
        lay = self.layers[i]
        h, x = fk.rms_norm(
            o_part, lay.post_w, lay.post_eps, round_first=True, residual=x
        )
        act = fk.linear(h, lay.gate_up, glu=True)
        return x, fk.linear(act, lay.down_w, split=True)

    def head_stage(self, x: Tensor, pending: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Final norm, LM head and argmax (token ids, also with ``vocab``)."""
        hidden, _ = fk.rms_norm(
            pending, self.norm_w, self.norm_eps, round_first=True, residual=x
        )
        logits, drafts = fk.linear_argmax(hidden, self.lm_w, self.vocab)
        return hidden, logits, drafts
