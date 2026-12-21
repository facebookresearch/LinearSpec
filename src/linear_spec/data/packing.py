# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Whole-document packing of validated local captures, before device transfer."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

Batch = dict[str, Tensor]
Reader = Callable[[Path], Batch]


def anchor_mask(loss_mask: Tensor, document_ids: Tensor, block_size: int) -> Tensor:
    """Select starts without changing the supervision mask for proposal slots.

    As for a standalone capture, exclude the last B starts, not just B-1.
    IDs are unique per contiguous document, so comparing the endpoints
    suffices. A sparse mask must also supervise something beyond slot zero.
    """
    starts = torch.zeros_like(loss_mask, dtype=torch.bool)
    if loss_mask.size(-1) > block_size:
        windows = loss_mask.unfold(-1, block_size + 1, 1)
        docs = document_ids[..., :-block_size]
        starts[..., :-block_size] = (
            windows[..., 0].bool()
            & windows[..., 1:block_size].any(dim=-1)
            & (docs >= 0)
            & (docs == document_ids[..., block_size:])
        )
    return starts


@dataclass(frozen=True, slots=True)
class Document:
    path: Path
    length: int
    anchors: int
    image: bool
    dtype: torch.dtype

    @classmethod
    def inspect(cls, path: Path, batch: Batch, budget: int, block: int) -> Document:
        length = batch["input_ids"].size(1)
        if length > budget:
            raise ValueError(f"{path}: {length} tokens exceed --pack-length {budget}")
        starts = anchor_mask(batch["loss_mask"], batch["document_ids"], block)
        return cls(
            path,
            length,
            int(starts.sum()),
            "position_ids" in batch,
            batch["hidden_states"].dtype,
        )


def collate(
    documents: Sequence[Document],
    read: Reader,
    budget: int,
    block: int,
    *,
    mrope: bool,
) -> Batch:
    """Materialize one fixed-width pack, mapping only one capture at a time.

    ``mrope`` selects three axes for the entire phase, including text-only
    packs. Drafts that use physical positions always take the one-axis path.
    """
    if not documents or sum(doc.length for doc in documents) > budget:
        raise ValueError("Expected a nonempty pack of whole documents within budget")
    shape = (1, budget)
    result = {
        "input_ids": torch.zeros(shape, dtype=torch.long),
        "target_ids": torch.zeros(shape, dtype=torch.long),
        "loss_mask": torch.zeros(shape, dtype=torch.bool),
        "document_ids": torch.full(shape, -1, dtype=torch.long),
        "position_ids": torch.zeros(
            (1, 3, budget) if mrope else shape, dtype=torch.long
        ),
    }
    offset = 0
    for index, doc in enumerate(documents):
        batch = read(doc.path)
        if not doc.anchors or Document.inspect(doc.path, batch, budget, block) != doc:
            raise ValueError(f"{doc.path}: capture changed after packing was planned")
        hidden = batch["hidden_states"]
        if not index:
            result["hidden_states"] = hidden.new_zeros((1, budget, hidden.size(-1)))
        elif hidden.dtype != result["hidden_states"].dtype:
            raise ValueError(f"{doc.path}: inconsistent hidden state dtype in pack")
        # Nonfinite context values are unsafe even in masked rows (0 * NaN).
        # Reduce directly rather than allocating a boolean [T, layers * width].
        if not torch.isfinite(torch.stack(torch.aminmax(hidden))).all():
            raise ValueError(f"{doc.path}: non-finite captured hidden states")
        rows = slice(offset, offset + doc.length)
        for key in ("input_ids", "target_ids", "loss_mask", "hidden_states"):
            result[key][:, rows] = batch[key]
        result["document_ids"][:, rows] = index
        # Never offset the captured coordinates or use them to gather labels.
        result["position_ids"][..., rows] = (
            batch["position_ids"] if mrope and doc.image else torch.arange(doc.length)
        )
        offset += doc.length
        del batch, hidden
    return result
