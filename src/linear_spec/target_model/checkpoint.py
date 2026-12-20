# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Load target-layer tensors from a Hugging Face safetensors checkpoint."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable

import torch
from safetensors import safe_open
from torch import Tensor

from .qwen35_gdn import GDNDims, GDNWeights

# Multimodal Qwen3.5 checkpoints nest the decoder under `language_model`.
_LAYER_PREFIXES = ("model.language_model.layers.", "model.layers.")


def text_config(model_dir: str) -> dict[str, object]:
    with open(os.path.join(model_dir, "config.json")) as f:
        config = json.load(f)
    return config.get("text_config", config)


def weight_map(model_dir: str) -> dict[str, str]:
    """Tensor name -> safetensors file name."""
    index = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            return json.load(f)["weight_map"]
    with safe_open(os.path.join(model_dir, "model.safetensors"), framework="pt") as f:
        return dict.fromkeys(f.keys(), "model.safetensors")


def load_tensors(
    model_dir: str,
    names: Iterable[str],
    files: dict[str, str],
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> dict[str, Tensor]:
    by_file: dict[str, list[str]] = {}
    for name in names:
        by_file.setdefault(files[name], []).append(name)
    out = {}
    for file, keys in by_file.items():
        with safe_open(os.path.join(model_dir, file), framework="pt") as f:
            for key in keys:
                out[key] = f.get_tensor(key).to(device=device, dtype=dtype)
    return out


def layer_prefix(files: dict[str, str], layer: int) -> str:
    for prefix in _LAYER_PREFIXES:
        if f"{prefix}{layer}.input_layernorm.weight" in files:
            return f"{prefix}{layer}."
    raise KeyError(f"decoder layer {layer} not found")


def load_gdn_weights(
    model_dir: str,
    layer: int,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> GDNWeights:
    files = weight_map(model_dir)
    prefix = layer_prefix(files, layer)
    attn = prefix + "linear_attn."
    names = {
        "input_norm": prefix + "input_layernorm.weight",
        "in_proj_qkv": attn + "in_proj_qkv.weight",
        "in_proj_z": attn + "in_proj_z.weight",
        "in_proj_b": attn + "in_proj_b.weight",
        "in_proj_a": attn + "in_proj_a.weight",
        "conv1d": attn + "conv1d.weight",
        "a_log": attn + "A_log",
        "dt_bias": attn + "dt_bias",
        "norm": attn + "norm.weight",
        "out_proj": attn + "out_proj.weight",
    }
    tensors = load_tensors(model_dir, names.values(), files, dtype, device)
    loaded = {field: tensors[name] for field, name in names.items()}
    loaded["conv1d"] = loaded["conv1d"].squeeze(1)
    return GDNWeights(dims=GDNDims.from_text_config(text_config(model_dir)), **loaded)


def linear_dims(model_dir: str) -> GDNDims:
    return GDNDims.from_text_config(text_config(model_dir))
