# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Opt-in packing adapter for the local capture trainer."""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Iterable, Iterator
from pathlib import Path

import torch
from speculators.train.distributed_batch_sampler import (
    MultipackDistributedBatchSamplerV2,
)

from ..data.packing import Batch, Document, Reader, anchor_mask, collate
from .distributed import Workers
from .model import LinearSpecDraftModel


class PackedDraftModel(LinearSpecDraftModel):
    """Restrict only start selection; leave slot labels and checkpoint keys alone."""

    @torch.compiler.disable
    def _build_attention_mask(self, loss_mask, max_anchors, document_ids, device):
        # The inherited sampler excludes only the *pack's* last block. Shrinking
        # loss_mask in the collator instead would also discard valid tail labels.
        starts = anchor_mask(loss_mask, document_ids, self.block_size)
        return super()._build_attention_mask(starts, max_anchors, document_ids, device)

    def check_packing(self, budget: int) -> None:
        if not 2 <= self.block_size < budget:
            raise ValueError("--pack-length must exceed the draft block size")
        # Dynamic scaling can change a document's frequencies with its neighbors.
        rotary = self.top[-1].rotary if self.top else self.rotary_emb
        if getattr(rotary, "rope_type", None) != "default":
            raise ValueError("Packing requires fixed default rotary frequencies")
        if self._attn_impl not in ("eager", "simple_flex_attention"):
            raise ValueError("Unsupported attention implementation for packing")


def _manifest(paths: list[Path], read: Reader, budget: int, block: int, size: int):
    documents = []
    for path in paths:
        doc = Document.inspect(path, read(path), budget, block)
        if doc.anchors:
            if documents and doc.dtype != documents[0].dtype:
                raise ValueError(f"{path}: inconsistent hidden state dtype in phase")
            documents.append(doc)
    if len(documents) < size:
        raise ValueError(
            f"Need at least {size} eligible captures for one packed update; "
            f"found {len(documents)} of {len(paths)}"
        )
    return documents, len(paths) - len(documents)


class PackedPlan:
    """One V2 sampler per rank, with a shared manifest and exact LR horizon.

    Keep only the sampler's current epoch of indices. An epoch's length can
    change with the shuffle, so replay the same deterministic epoch seeds
    after the count pass instead of multiplying the first length by epochs.
    """

    def __init__(
        self,
        args: Namespace,
        workers: Workers,
        model: PackedDraftModel,
        paths: list[Path],
        read: Reader,
    ):
        self.budget = args.pack_length
        self.block = model.block_size
        self.read = read
        self.workers = workers
        self.documents, self.skipped = workers.from_primary(
            "packed capture selection",
            lambda: _manifest(paths, read, self.budget, self.block, workers.size),
        )
        # Preserve the standalone baseline convention: even for images those
        # decoders use physical text positions, restarted in each document.
        self.mrope = bool(model.top) and any(doc.image for doc in self.documents)
        with workers.checked("packed schedule"):
            self.sampler = MultipackDistributedBatchSamplerV2(
                batch_max_length=self.budget,
                lengths=[doc.length for doc in self.documents],
                num_replicas=workers.size,
                rank=workers.rank,
                seed=args.seed,
                truncate_long_samples=False,
            )
            self.sizes = []
            self.horizon = 0
            for epoch in range(args.epochs):
                self.sampler.set_epoch(epoch)
                updates = len(self.sampler)
                if not updates:
                    raise ValueError(f"No complete packed update for epoch {epoch + 1}")
                self.sizes.append(updates)
                self.horizon += updates
                if args.max_steps is not None and self.horizon >= args.max_steps:
                    self.horizon = args.max_steps
                    break
        workers.check_schedule(
            (
                self.budget,
                self.block,
                self.mrope,
                args.seed,
                args.max_anchors,
                args.log_every,
                args.lr,
                self.sizes,
                self.horizon,
            )
        )
        self.documents_trained = self.tokens_trained = 0
        self.dropped: list[int | None] = []

    def batches(self, epoch: int) -> Iterator:
        with self.workers.checked("packed epoch"):
            self.sampler.set_epoch(epoch)
            if len(self.sampler) != self.sizes[epoch]:
                raise ValueError("Packed schedule changed after planning")
            batches = iter(self.sampler)
        self.local_docs = self.local_tokens = self.local_steps = 0
        return batches

    def load(self, indices: Iterable[int]) -> tuple[Batch, int]:
        docs = [self.documents[i] for i in indices]
        batch = collate(docs, self.read, self.budget, self.block, mrope=self.mrope)
        self.local_steps += 1
        self.local_docs += len(docs)
        self.local_tokens += sum(doc.length for doc in docs)
        return batch, sum(doc.anchors for doc in docs)

    def finish_epoch(self, epoch: int) -> None:
        docs, tokens = self.workers.pack_totals(self.local_docs, self.local_tokens)
        self.documents_trained += docs
        self.tokens_trained += tokens
        # A user-imposed step limit is not a sampler drop.
        complete = self.local_steps == self.sizes[epoch]
        self.dropped.append(len(self.documents) - docs if complete else None)

    def summary(self, steps: int) -> dict:
        packs = steps * self.workers.size
        return {
            "pack_length": self.budget,
            "world_size": self.workers.size,
            "packs_trained": packs,
            "documents_trained": self.documents_trained,
            "tokens_trained": self.tokens_trained,
            "padding_tokens": packs * self.budget - self.tokens_trained,
            "dropped_documents_by_epoch": self.dropped,
        }
