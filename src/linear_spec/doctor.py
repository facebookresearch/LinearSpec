# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Check dependencies and hardware for one LinearSpec workflow, without downloads."""

from __future__ import annotations

import argparse
import json
import shutil
from importlib import metadata
from typing import NamedTuple

from packaging.specifiers import SpecifierSet


class Device(NamedTuple):
    capability: tuple[int, int]
    sms: int
    bf16: bool


def device_info() -> Device | None:
    import torch

    if not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(0)
    return Device(
        (props.major, props.minor),
        props.multi_processor_count,
        torch.cuda.is_bf16_supported(),
    )


def package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


_TRAIN = {
    "speculators": "0.9.0.dev45",
    "hs-connectors": "0.8.1a45",
    "transformers": "5.16.1",
    "datasets": "5.0.1",
    "pydantic": ">=2",
}
_SERVE = {"sglang": "0.5.21", "sglang-kernel": "0.4.7", "transformers": "5.12.1"}


def inspect_workflow(mode: str, gpu: Device | None) -> dict:
    """Choose a recommendation, never launch a service or silently install packages."""
    full_a100 = gpu is not None and gpu.capability == (8, 0) and gpu.sms == 108
    if mode == "auto":
        mode = "serve" if full_a100 and package_version("sglang") else "reference"
    required = {
        "torch": ">=2.9",
        "numpy": ">=2.0",
        "safetensors": ">=0.6.2",
        "packaging": ">=23",
    }
    tools = []
    errors = []
    if mode == "serve":
        required.update(
            _SERVE, torch="2.13.0", triton="3.7.1", **{"flashinfer-python": "0.6.18"}
        )
        tools = ["nvcc", "ninja", "c++"]
        if not full_a100:
            errors.append(
                "Fused LinearSpec needs an SM80 GPU with 108 SMs. See docs/reference.md for text generation."
            )
    elif mode in ("train", "vision", "reference"):
        required.update(_TRAIN)
        if mode == "vision":
            required.update(Pillow=">=10.1", torchvision="0.28.0")
        if mode in ("train", "vision"):
            required.update(
                torch="2.13.0", triton="3.7.1", **{"flash-linear-attention": "0.5.2"}
            )
    elif mode == "core":
        required.update(pytest=">=8")
    else:
        raise ValueError(f"Unknown mode: {mode}")
    versions = {name: package_version(name) for name in required}
    for name, version in versions.items():
        if version is None:
            errors.append(f"Missing {name}")
            continue
        constraint = required[name]
        spec = constraint if constraint.startswith(">=") else f"=={constraint}"
        if version not in SpecifierSet(spec):
            errors.append(f"{name}: expected {constraint}, found {version}")
    errors.extend(
        f"Missing executable: {name}" for name in tools if not shutil.which(name)
    )
    return {
        "workflow": mode,
        "gpu": gpu._asdict() if gpu else None,
        "packages": versions,
        "issues": errors,
        "guide": {
            "serve": "docs/inference.md",
            "reference": "docs/reference.md",
            "vision": "docs/multimodal.md",
            "train": "docs/training.md",
            "core": "docs/setup.md",
        }[mode],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=("core", "train", "vision", "serve", "reference", "auto"),
        nargs="?",
        default="auto",
    )
    mode = parser.parse_args().mode
    gpu = device_info() if mode != "core" and package_version("torch") else None
    report = inspect_workflow(mode, gpu)
    print(json.dumps(report, indent=2))
    if report["issues"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
