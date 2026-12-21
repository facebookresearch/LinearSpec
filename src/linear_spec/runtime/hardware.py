# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Device policy for the inline CUDA heads. Do not initialize CUDA on import."""

from __future__ import annotations

import os
from typing import Any

SM90_OPT_IN = "LINEAR_SPEC_EXPERIMENTAL_SM90"
_SM_COUNTS = {80: 108, 90: 132}


def fused_arch(props: Any, *, allow_sm90: bool = True) -> int:
    """Return the native SASS target, not a minimum compute capability.

    The experimental target is the full 96 GB H100 (about 95.1 GiB visible).
    Neither compute capability nor the SM count alone identifies that device.
    """
    cc = props.major, props.minor
    if cc == (8, 0) and props.multi_processor_count == _SM_COUNTS[80]:
        return 80
    if (
        allow_sm90
        and os.environ.get(SM90_OPT_IN) == "1"
        and cc == (9, 0)
        and props.multi_processor_count == _SM_COUNTS[90]
        and getattr(props, "name", "") in ("NVIDIA H100", "NVIDIA H100 96GB HBM3")
        and 95 * 2**30 <= getattr(props, "total_memory", 0) <= 96 * 2**30
    ):
        return 90
    message = "Fused serving requires a full NVIDIA A100 (SM80, 108 SMs)"
    if allow_sm90:
        message += (
            f" or, EXPERIMENTAL with {SM90_OPT_IN}=1, "
            "a full NVIDIA H100 96 GB (SM90, 132 SMs) for LinearSpec 4B"
        )
    raise ValueError(message)


def current_arch(device: Any = None) -> int:
    """The extension launches raw pointers on the current device's stream."""
    import torch

    index = torch.cuda.current_device()
    if device is not None and device != torch.device("cuda", index):
        raise ValueError(
            f"Head weights on {device}, but current device is cuda:{index}"
        )
    return fused_arch(torch.cuda.get_device_properties(index))


def cuda_flags(arch: int) -> list[str]:
    """Build a native image only; never rely on PTX forward compatibility."""
    return [
        "-O3",
        f"-gencode=arch=compute_{arch},code=sm_{arch}",
        f"-DLS_ARCH={arch}",
        f"-DLS_SMS={_SM_COUNTS[arch]}",
    ]
