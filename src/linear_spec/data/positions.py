# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Share local capture position checks between training and offline evaluation."""

from __future__ import annotations

from typing import Protocol

import torch
from torch import Tensor


class _Capture(Protocol):
    def metadata(self) -> dict[str, str] | None: ...

    def keys(self) -> list[str]: ...

    def get_tensor(self, name: str) -> Tensor: ...


def read_positions(capture: _Capture, mask: Tensor) -> dict[str, Tensor]:
    """Return optional [1, 3, T] M-RoPE coordinates for a single document.

    Images belong to the prompt. The answer must consist entirely of text,
    so all three axes advance in lockstep from the first supervised anchor.
    The offset is relative to physical token indices, not to the image grid.
    """
    keys = set(capture.keys())
    if "mrope_positions" not in keys:
        if (capture.metadata() or {}).get("modality") == "image" or keys.intersection(
            {"image_grid_thw", "mrope_position_delta"}
        ):
            raise ValueError("Image captures must include mrope_positions")
        return {}
    pos = capture.get_tensor("mrope_positions")
    if (
        pos.shape != (3, mask.numel())
        or mask.ndim != 1
        or pos.dtype not in (torch.int32, torch.int64)
        or (pos < 0).any()
    ):
        raise ValueError("Expected three nonnegative integer position axes [3, T]")
    supervised = mask.nonzero(as_tuple=True)[0]
    if not len(supervised) or supervised[0] == 0:
        raise ValueError(
            "Image captures require a prompt and a supervised text response"
        )
    start = int(supervised[0])
    offset = int(pos[0, start]) - start
    expected = torch.arange(start, mask.numel(), device=pos.device) + offset
    if not (pos[:, start:] == expected[None]).all():
        raise ValueError("M-RoPE response positions must advance as text on all axes")
    if "mrope_position_delta" in keys:
        delta = capture.get_tensor("mrope_position_delta")
        if (
            delta.numel() != 1
            or delta.dtype not in (torch.int32, torch.int64)
            or delta.item() != offset
        ):
            raise ValueError("mrope_position_delta disagrees with response positions")
    return {"position_ids": pos.long().unsqueeze(0)}
