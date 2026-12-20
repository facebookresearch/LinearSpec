# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Single-node torchrun support for the capture trainer."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel


@dataclass(frozen=True)
class Workers:
    device: str
    rank: int = 0
    size: int = 1

    @contextmanager
    def checked(self, stage: str) -> Iterator[None]:
        """Agree on local failures before entering the next DDP collective."""
        if self.size == 1:
            yield
            return
        cause = None
        try:
            yield
        except Exception as exc:
            cause = exc
        failed = torch.tensor(int(cause is not None), device=self.device)
        dist.all_reduce(failed, op=dist.ReduceOp.MAX)
        if failed.item():
            detail = None
            if cause is not None:
                detail = f"rank {self.rank}, {stage}: {type(cause).__name__}: {cause}"
            errors: list[str | None] = [None] * self.size
            dist.all_gather_object(errors, detail)
            raise RuntimeError("; ".join(msg for msg in errors if msg)) from cause

    def manifest(self, paths: list[Path], block: int) -> tuple[list[Path], int]:
        """Filter once, before shuffling. Never skip a rank during a DDP step."""
        if self.size == 1:
            return paths, 0
        result: list[tuple[list[Path], int]] = [([], 0)]
        with self.checked("capture selection"):
            if self.rank == 0:
                eligible = []
                for path in paths:
                    with safe_open(str(path), framework="pt", device="cpu") as f:
                        mask = f.get_tensor("loss_mask")
                    if mask.ndim != 1 or not ((mask == 0) | (mask == 1)).all():
                        raise ValueError(f"{path}: expected a binary loss_mask vector")
                    if mask[:-block].any():
                        eligible.append(path)
                if len(eligible) < self.size:
                    raise ValueError(
                        f"Need at least {self.size} eligible captures for one DDP "
                        f"update; found {len(eligible)} of {len(paths)}"
                    )
                result[0] = (eligible, len(paths) - len(eligible))
        dist.broadcast_object_list(result, src=0)
        return result[0]

    def shard(self, paths: list[Path]) -> list[Path]:
        if self.size == 1:
            return paths
        end = len(paths) - len(paths) % self.size
        return paths[self.rank : end : self.size]

    def wrap(self, model: nn.Module) -> nn.Module:
        if self.size == 1:
            return model
        # Recomputed verifier buffers are frozen and identical on every rank.
        return DistributedDataParallel(
            model,
            device_ids=[self.rank] if self.device == "cuda" else None,
            forward_sync_buffers=False,
            gradient_as_bucket_view=True,
        )

    def metrics(self, loss: Tensor, count: int, metrics: dict[str, Tensor]) -> dict:
        if self.size == 1:
            return {"loss": loss.item(), "anchors": count}
        # Match DDP's mean of the per-document objectives, not a token-weighted
        # loss. Token accuracy, by contrast, pools the supervised slots.
        totals = torch.stack(
            [
                loss.detach().double(),
                loss.new_tensor(count, dtype=torch.float64),
                metrics["full_acc_sum"].double(),
                metrics["full_acc_total"].double(),
            ]
        )
        dist.all_reduce(totals)
        summed_loss, anchors, correct, slots = totals.tolist()
        return {
            "loss": summed_loss / self.size,
            "anchors": int(anchors),
            "supervised_slots": int(slots),
            "accuracy": correct / slots,
            "world_size": self.size,
        }


@contextmanager
def local_workers(device: str) -> Iterator[Workers]:
    """Bind each process to its local device before constructing the model."""
    size = int(os.environ.get("WORLD_SIZE", "1"))
    if size == 1:
        yield Workers(device)
        return
    rank = int(os.environ.get("LOCAL_RANK", "-1"))
    if (
        not 0 <= rank < size
        or int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != size
        or int(os.environ.get("RANK", "-1")) != rank
    ):
        raise ValueError("Use torchrun with --nnodes=1 and one process per device")
    if device == "cuda":
        if size > torch.cuda.device_count():
            raise ValueError("DDP needs one visible CUDA device per local rank")
        torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl" if device == "cuda" else "gloo")
    try:
        yield Workers(device, rank, size)
    finally:
        dist.destroy_process_group()
