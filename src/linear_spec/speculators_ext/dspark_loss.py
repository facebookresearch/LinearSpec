# Copyright (c) Meta Platforms, Inc. and affiliates.

"""The paper's DSpark baseline: vanilla Markov factors and V3 D-PACE CE."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from .model import LinearSpecConfig


def is_dspark_recipe(config: LinearSpecConfig) -> bool:
    """Recognize the released DSpark layouts, including restored drafts."""
    layer = config.transformer_layer_config
    if (
        config.top_layers
        or config.markov_head != "vanilla"
        or config.markov_pointer
        or config.markov_rank != 256
        or config.block_size != 16
        or layer.num_hidden_layers != 6
        or layer.hidden_size not in (2048, 2560, 4096)
    ):
        return False
    captures = (
        [2, 5, 8, 11, 13, 16, 19, 22]
        if layer.hidden_size == 2048
        else [2, 6, 10, 14, 18, 22, 26, 30]
    )
    return (
        config.aux_hidden_state_layer_ids == captures
        and not config.sample_from_anchor
        and not config.sliding_window_non_causal
        and not config.slot_embedding
        and not config.gdn_layers
        and not config.state_layer_map
        and config.draft_vocab_size == layer.vocab_size
        and layer.num_attention_heads == 32
        and layer.num_key_value_heads == 8
        and layer.head_dim == 128
        and layer.sliding_window == 4096
        and layer.layer_types == ["sliding_attention"] * 5 + ["full_attention"]
    )


@torch.compiler.disable
def pad_short_queries(model, docs: Tensor, anchors: Tensor, valid: Tensor):
    """Complete a 128-query FlexAttention tile without sampling extra labels."""
    pad = 128 // model.block_size - anchors.numel()
    if pad <= 0 or not anchors.numel():
        raise ValueError("Expected a nonempty partial query tile")
    # A duplicate start has a valid physical block but no supervised slots.
    # Independent draft blocks cannot attend to each other.
    padded = torch.cat((anchors, anchors[:1].expand(pad)))
    keep = torch.cat((valid, valid.new_zeros(pad)))
    args = (docs, docs.size(-1), padded, docs.device)
    full = model._create_attention_mask(*args)
    sliding = model._create_attention_mask(*args, sliding_window=model.sliding_window)
    return full, sliding, padded, keep


@torch.no_grad()
def verifier_argmax(
    last: Tensor, positions: Tensor, norm: nn.Module, head: nn.Linear
) -> Tensor:
    """The online target path. Reuse a projection for overlapping blocks."""
    project_all = positions.numel() > last.shape[1]
    rows = last[0] if project_all else last[0, positions]
    ids = torch.empty(rows.shape[0], dtype=torch.long, device=rows.device)
    for start in range(0, rows.shape[0], 4096):
        part = slice(start, start + 4096)
        ids[part] = head(norm(rows[part])).argmax(-1)
    return (ids[positions] if project_all else ids)[None]


def _metrics(
    loss: Tensor, pred: Tensor, targets: Tensor, mask: Tensor, block_size: int
) -> dict[str, Tensor]:
    from speculators.models.metrics import (
        compute_accepted_length_counts,
        compute_accuracy_multi_step,
    )

    slots = torch.arange(pred.shape[1], device=pred.device)[None] % block_size
    correct, total = compute_accuracy_multi_step(pred, targets, mask, slots, block_size)
    metrics = {
        "loss_sum": loss.detach().clone(),
        "loss_total": loss.new_ones(()),
        "full_acc_sum": correct[1:].sum(),
        "full_acc_total": total[1:].sum(),
    }
    for pos in range(1, block_size):
        metrics[f"position_{pos}_acc_sum"] = correct[pos]
        metrics[f"position_{pos}_acc_total"] = total[pos]
    metrics["eal_sum"], metrics["eal_total"] = compute_accepted_length_counts(
        (pred == targets).reshape(-1, block_size)[:, 1:],
        mask.bool().reshape(-1, block_size)[:, 1:],
    )
    return metrics


@torch.compiler.disable
def compute_dspark_loss(
    hidden: Tensor,
    head: nn.Linear,
    target_ids: Tensor,
    loss_mask: Tensor,
    block_size: int,
    *,
    low: Tensor,
    low_head: nn.Linear,
    rows: int = 2048,
    dpace_alpha: float = 0.5,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Score aligned blocks with W1[previous token] and W2, without a pointer.

    V3 computes the gradients for the draft hidden states, W1 lookups and W2
    inside the chunk loop. In particular, the 4B baseline also uses V3.
    """
    if block_size != 16 or rows <= 0 or rows % block_size:
        raise ValueError("DSpark requires positive multiples of 16 CE rows")
    if head.weight.requires_grad or head.bias is not None:
        raise ValueError("DSpark requires a frozen, bias-free vocabulary projection")
    if low is None or low_head is None or low_head.bias is not None:
        raise ValueError("DSpark requires vanilla Markov factors and a bias-free W2")
    layout = hidden.shape[:2]
    if (
        hidden.ndim != 3
        or layout[0] != 1
        or not layout[1]
        or layout[1] % block_size
        or target_ids.shape != layout
        or loss_mask.shape != layout
        or low.shape != (*layout, low_head.in_features)
        or head.in_features != hidden.shape[-1]
        or head.out_features != low_head.out_features
    ):
        raise ValueError("Expected aligned DSpark blocks and matching projections")
    if (
        not hidden.is_cuda
        or not torch.is_autocast_enabled("cuda")
        or torch.get_autocast_dtype("cuda") != torch.bfloat16
    ):
        raise ValueError("DSpark paper training requires CUDA with BF16 autocast")
    tensors = (head.weight, low, low_head.weight, target_ids, loss_mask)
    if any(t.device != hidden.device for t in tensors):
        raise ValueError("DSpark tensors must be on the same CUDA device")
    # V3 gathers even the masked labels before weighting the rows.
    if (
        target_ids.dtype != torch.long
        or ((target_ids < 0) | (target_ids >= head.out_features)).any()
    ):
        raise ValueError("Expected in-vocabulary int64 target IDs, even at anchors")
    if loss_mask[:, ::block_size].any() or ((loss_mask != 0) & (loss_mask != 1)).any():
        raise ValueError("Expected a binary DSpark mask with slot zero excluded")

    from .fused_head_loss import fused_head_loss

    loss, _, pred, _, _ = fused_head_loss(
        hidden,
        head,
        target_ids,
        loss_mask,
        block_size,
        dpace_alpha,
        rows,
        low,
        low_head,
    )
    return loss, _metrics(loss, pred, target_ids, loss_mask, block_size)
