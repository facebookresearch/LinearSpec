# Copyright (c) Meta Platforms, Inc. and affiliates.

"""D-PACE cross-entropy with checkpointed output projections."""

from __future__ import annotations

from functools import partial

import torch
import torch.nn.functional as F
from speculators.losses import compound_loss, dpace_loss_decay
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint


def project_logits(
    hidden: Tensor,
    head: nn.Linear,
    low: Tensor | None,
    low_head: nn.Linear | None,
    boost: tuple[Tensor, Tensor] | None,
) -> Tensor:
    """Apply the vocabulary projection, Markov factor and exact pointer boost."""
    logits = head(hidden)
    if low is not None:
        if low_head is None:
            raise ValueError("Missing Markov projection")
        logits = logits + low_head(low).to(logits.dtype)
    if boost is not None:
        ids, value = boost
        logits = logits.scatter_add(
            -1, ids[..., None], value[..., None].to(logits.dtype)
        )
    return logits


def compute_metrics_from_hidden(
    hidden: Tensor,
    head: nn.Linear,
    target_ids: Tensor,
    loss_mask: Tensor,
    block_size: int,
    *,
    rows: int = 256,
    low: Tensor | None = None,
    low_head: nn.Linear | None = None,
    boost: tuple[Tensor, Tensor] | None = None,
    dpace_alpha: float = 0.5,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Recompute each chunk's logits during backward, not the decoder blocks.

    D-PACE depends on *all* slots in a block. Chunk only the projection and
    per-row CE; apply the position weights after reassembling the blocks.
    """
    if rows <= 0:
        raise ValueError("CE chunk size must be positive")

    def score(
        h: Tensor, y: Tensor, z: Tensor | None, pointer: tuple[Tensor, Tensor] | None
    ):
        logits = project_logits(h, head, z, low_head, pointer)
        ce = F.cross_entropy(logits.float(), y, reduction="none")
        return ce, logits.detach().argmax(-1)

    losses, preds = [], []
    for start in range(0, hidden.size(1), rows):
        part = slice(start, start + rows)
        z = None if low is None else low[0, part]
        pointer = None if boost is None else (boost[0][0, part], boost[1][0, part])
        ce, pred = checkpoint(
            score, hidden[0, part], target_ids[0, part], z, pointer, use_reentrant=False
        )
        losses.append(ce)
        preds.append(pred)
    ce = torch.cat(losses)[None]
    positions = torch.arange(ce.size(1), device=ce.device)[None] % block_size
    loss, _ = compound_loss(
        ce,
        target_ids,
        loss_mask,
        positions,
        loss_config={"ce": (lambda elementwise, _targets: elementwise, 1.0)},
        decay_fn=partial(
            dpace_loss_decay,
            loss_mask=loss_mask,
            block_size=block_size,
            dpace_alpha=dpace_alpha,
        ),
    )
    correct = torch.cat(preds)[None] == target_ids
    return loss, {
        "loss_sum": loss.detach(),
        "loss_total": loss.new_ones(()),
        "full_acc_sum": (correct & loss_mask.bool()).sum(),
        "full_acc_total": loss_mask.sum(),
    }
