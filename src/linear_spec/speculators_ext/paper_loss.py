# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Select the original LinearSpec head loss without changing reference runs."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Literal

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from .model import LinearSpecConfig

Version = Literal["v2", "v3"]


def paper_version(config: LinearSpecConfig) -> Version | None:
    """Identify released LinearSpec layouts by verifier width and copied layers.

    The draft transformer itself has zero additional layers; its depth does
    not distinguish the 4B and 9B targets. Baselines use a separate trainer path.
    """
    if (
        config.block_size != 16
        or config.top_lift_rank != 256
        or not config.markov_pointer
        or config.markov_head != "gdn"
        or config.markov_rank != 256
    ):
        return None
    width = config.transformer_layer_config.hidden_size
    if width == 2048 and config.top_layers == [20, 21, 22, 23]:
        return "v3"
    if config.top_layers == [28, 29, 30, 31]:
        if width == 2560:
            return "v2"
        if width == 4096:
            return "v3"
    return None


def _elementwise(ce: Tensor, _target: Tensor) -> Tensor:
    return ce


@torch.compiler.disable
def compute_paper_loss(
    hidden: Tensor,
    head: nn.Linear,
    target_ids: Tensor,
    loss_mask: Tensor,
    block_size: int,
    *,
    version: Version,
    rows: int = 2048,
    low: Tensor,
    low_head: nn.Linear,
    boost: tuple[Tensor, Tensor],
    dpace_alpha: float = 0.5,
) -> tuple[Tensor, dict[str, Tensor]]:
    """D-PACE on aligned 16-slot blocks with a trainable Markov correction.

    Keep the checks and per-chunk launch loop outside Dynamo. The original
    implementations compile the V2 row statistics or invoke V3 Triton kernels.
    Each kernel receives only one chunk, never a full sequence of logits.
    """
    if version not in ("v2", "v3"):
        raise ValueError("Expected v2 or v3 for the paper loss")
    if block_size != 16 or rows <= 0 or rows % block_size:
        raise ValueError("Paper training requires positive multiples of 16 CE rows")
    if (
        not hidden.is_cuda
        or not torch.is_autocast_enabled("cuda")
        or torch.get_autocast_dtype("cuda") != torch.bfloat16
    ):
        raise ValueError("Paper training requires CUDA with BF16 autocast")
    if head.weight.requires_grad or head.bias is not None:
        raise ValueError(
            "Paper training requires a frozen, bias-free target projection"
        )
    if low is None or low_head is None or low_head.bias is not None or boost is None:
        raise ValueError("Expected a bias-free Markov projection and pointer boost")
    ids, amount = boost
    layout = hidden.shape[:2]
    if (
        hidden.ndim != 3
        or layout[0] != 1
        or not layout[1]
        or layout[1] % block_size
        or low.ndim != 3
        or low.shape[:2] != layout
        or any(t.shape != layout for t in (target_ids, loss_mask, ids, amount))
        or head.in_features != hidden.shape[-1]
        or low_head.in_features != low.shape[-1]
        or head.out_features != low_head.out_features
    ):
        raise ValueError("Expected aligned blocks and matching projection dimensions")
    tensors = (target_ids, loss_mask, ids, amount, low, head.weight, low_head.weight)
    if any(t.device != hidden.device for t in tensors):
        raise ValueError("All paper loss tensors must be on the same CUDA device")
    # Even masked slots are gathered before weighting. Do not accept -100 or
    # out-of-range labels, which are valid sentinels in some other CE APIs.
    if any(t.dtype != torch.long for t in (target_ids, ids)):
        raise ValueError("Expected int64 target and pointer token IDs")
    invalid = (
        (target_ids < 0)
        | (target_ids >= head.out_features)
        | (ids < 0)
        | (ids >= head.out_features)
    )
    if invalid.any():
        raise ValueError("Target and pointer token IDs must be in the vocabulary")

    if version == "v3":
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
            (ids, amount.contiguous()),
        )
    else:
        from speculators.losses import compound_loss, dpace_loss_decay

        from .paper_ce_v2 import chunked_linear_ce

        ce, pred, _ = chunked_linear_ce(
            hidden, head, target_ids, rows, low, low_head, boost
        )
        positions = torch.arange(ce.shape[1], device=ce.device)[None] % block_size
        loss, _ = compound_loss(
            ce,
            target_ids,
            loss_mask,
            positions,
            loss_config={"ce": (_elementwise, 1.0)},
            decay_fn=partial(
                dpace_loss_decay,
                loss_mask=loss_mask,
                block_size=block_size,
                dpace_alpha=dpace_alpha,
            ),
        )
    return loss, {
        "loss_sum": loss.detach(),
        "loss_total": loss.new_ones(()),
        "full_acc_sum": ((pred == target_ids) & loss_mask.bool()).sum(),
        "full_acc_total": loss_mask.sum(),
    }
