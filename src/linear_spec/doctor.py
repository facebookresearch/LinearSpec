# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Check dependencies and hardware for one LinearSpec workflow, without downloads."""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Callable
from importlib import metadata
from typing import NamedTuple

from packaging.specifiers import SpecifierSet


class Device(NamedTuple):
    capability: tuple[int, int]
    sms: int
    bf16: bool
    name: str = ""
    total_memory: int = 0

    @property
    def major(self):
        return self.capability[0]

    @property
    def minor(self):
        return self.capability[1]

    @property
    def multi_processor_count(self):
        return self.sms


def device_info() -> Device | None:
    import torch

    if not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(0)
    return Device(
        (props.major, props.minor),
        props.multi_processor_count,
        torch.cuda.is_bf16_supported(including_emulation=False),
        props.name,
        props.total_memory,
    )


def package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


# Speculators and its connector must come from the same supported release.
_TRAIN_PAIRS = (("0.9.0", "0.9.0"), ("0.9.0.dev45", "0.8.1a45"))
_TRAIN = {
    "speculators": None,
    "hs-connectors": None,
    "transformers": "5.16.1",
    "datasets": "5.0.1",
    "pydantic": ">=2",
}
_SERVE = {
    "sglang": "0.5.21",
    "sglang-kernel": "0.4.7",
    "transformers": "5.12.1",
    "cuda-tile": "1.6.0rc5",
    "ninja": None,
    "torch": "2.13.0",
    "triton": "3.7.1",
    "flashinfer-python": "0.6.18",
}


def inspect_workflow(
    mode: str,
    gpu: Device | None,
    *,
    version_of: Callable[[str], str | None] | None = None,
) -> dict:
    """Choose a recommendation, never launch a service or silently install packages."""
    version_of = version_of or package_version
    bf16 = gpu is not None and gpu.bf16
    from .runtime.hardware import fused_arch

    arch = None
    if gpu and bf16:
        try:
            arch = fused_arch(gpu)
        except ValueError:
            pass
    if mode == "auto":
        mode = "serve" if arch and version_of("sglang") else "reference"
    required: dict[str, str | None] = {
        "torch": ">=2.9",
        "numpy": ">=2.0",
        "safetensors": ">=0.6.2",
        "packaging": ">=23",
    }
    tools = []
    errors = []
    hints = []
    device = "cuda" if bf16 and mode != "core" else "cpu"
    if mode in ("serve", "serve-torch"):
        required.update(_SERVE)
        if mode == "serve-torch":
            hints.append(
                "Experimental PyTorch head: pass --head-backend torch to runtime.serve."
            )
            if not bf16:
                errors.append(
                    "The SGLang PyTorch head needs an NVIDIA GPU with native BF16."
                )
                device = None
        else:
            tools = ["nvcc", "ninja", "c++"]
        if mode == "serve" and arch == 90:
            hints.append(
                "Experimental native SM90 JIT for LinearSpec 4B only. This probe does not read the model. "
                "For 2B/9B use doctor serve-torch; auto selects torch without --batched."
            )
        if mode == "serve" and not arch:
            errors.append(
                "The persistent LinearSpec head needs native BF16 and a full SM80 GPU with 108 SMs by default. "
                "See docs/reference.md for text generation."
            )
            device = None  # There is no CPU fallback in the fused server.
    elif mode in ("train", "vision", "reference"):
        required.update(_TRAIN)
        if mode == "reference":
            hints.append(
                f"Use python -m linear_spec.runtime.reference --device {device} "
                "with --target, --draft and --prompt in the training environment."
            )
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
    versions = {name: version_of(name) for name in required}
    for name, version in versions.items():
        constraint = required[name]
        if version is None:
            errors.append(f"Missing {name}")
        elif constraint is None:
            continue
        else:
            spec = constraint if constraint.startswith(">=") else f"=={constraint}"
            if version in SpecifierSet(spec):
                continue
            errors.append(f"{name}: expected {constraint}, found {version}")
        if name == "cuda-tile":
            hints.append(
                f"SGLang 0.5.21 needs a compatible cuda-tile=={constraint} wheel. "
                "The source archive is a placeholder. Use a fresh serving venv, "
                "not a global downgrade. See docs/setup.md#serving."
            )
    speculators = versions.get("speculators")
    connectors = versions.get("hs-connectors")
    if speculators and connectors:
        matched = any(
            speculators in SpecifierSet(f"=={spec}")
            and connectors in SpecifierSet(f"=={hs}")
            for spec, hs in _TRAIN_PAIRS
        )
        if not matched:
            expected = " or ".join(f"{spec} + {hs}" for spec, hs in _TRAIN_PAIRS)
            errors.append(
                f"speculators + hs-connectors: expected {expected}, "
                f"found {speculators} + {connectors}. See docs/setup.md#training-and-capture."
            )
    errors.extend(
        f"Missing executable: {name}" for name in tools if not shutil.which(name)
    )
    return {
        "workflow": mode,
        "device": device,
        "hints": hints,
        "gpu": gpu._asdict() if gpu else None,
        "packages": versions,
        "issues": errors,
        "guide": {
            "serve": "docs/inference.md",
            "serve-torch": "docs/inference.md",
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
        choices=(
            "core",
            "train",
            "vision",
            "serve",
            "serve-torch",
            "reference",
            "auto",
        ),
        nargs="?",
        default="auto",
    )
    mode = parser.parse_args().mode
    gpu = None
    probe_error = None
    if mode != "core" and package_version("torch"):
        try:
            gpu = device_info()
        except (ImportError, OSError, RuntimeError) as exc:
            # A broken CUDA library must not hide the package diagnostics.
            probe_error = f"Could not probe PyTorch/CUDA: {exc}"
    report = inspect_workflow(mode, gpu)
    if probe_error:
        report["issues"].append(probe_error)
    print(json.dumps(report, indent=2))
    if report["issues"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
