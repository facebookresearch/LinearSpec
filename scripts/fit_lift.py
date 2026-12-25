# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Initialize LinearSpec's entry projection from local training captures."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor

from linear_spec.lift import capture_layers, feature_names, fit_lift, valid_anchors


class FeatureReader:
    """Read only the target embedding, K/V paths and pre-convolution projections."""

    def __init__(self, model: str, device: str) -> None:
        from linear_spec.target_model import checkpoint

        config = checkpoint.text_config(model)
        self.device = device
        self.depth = int(config["num_hidden_layers"])
        self.layers = capture_layers(self.depth)
        self.eps = float(config["rms_norm_eps"])
        self.dtype = (
            torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32
        )
        files = checkpoint.weight_map(model)
        names = [
            "model.language_model.embed_tokens.weight",
            "model.embed_tokens.weight",
        ]
        self.embed_key = next((name for name in names if name in files), None)
        if self.embed_key is None:
            raise ValueError("Missing token embedding in the local Qwen checkpoint")
        self.prefix = {i: checkpoint.layer_prefix(files, i) for i in self.layers}
        selected = [self.embed_key]
        for i, prefix in self.prefix.items():
            selected.append(prefix + "input_layernorm.weight")
            if i in (self.layers[0], self.layers[-1]):
                for name in ("k_proj", "k_norm", "v_proj"):
                    selected.append(f"{prefix}self_attn.{name}.weight")
            else:
                selected.append(prefix + "linear_attn.in_proj_qkv.weight")
        self.weights = checkpoint.load_tensors(
            model, selected, files, self.dtype, device
        )

    def norm(self, x: Tensor, weight: Tensor) -> Tensor:
        # Dense Qwen3.5 uses an offset RMSNorm; keys are normalized per head.
        return F.rms_norm(x.float(), weight.shape, weight.float() + 1, self.eps).to(
            self.dtype
        )

    def features(self, tokens: Tensor, previous: dict[int, Tensor]) -> Tensor:
        result = [F.embedding(tokens, self.weights[self.embed_key])]
        first, *conv, last = self.layers
        for i in (first, last, *conv):
            prefix = self.prefix[i]
            row = self.norm(
                previous[i], self.weights[prefix + "input_layernorm.weight"]
            )
            if i in conv:
                result.append(
                    F.linear(
                        row, self.weights[prefix + "linear_attn.in_proj_qkv.weight"]
                    )
                )
            else:
                attn = prefix + "self_attn."
                norm = self.weights[attn + "k_norm.weight"]
                keys = F.linear(row, self.weights[attn + "k_proj.weight"])
                keys = self.norm(keys.unflatten(-1, (-1, norm.numel())), norm)
                result.extend(
                    [
                        keys.flatten(1),
                        F.linear(row, self.weights[attn + "v_proj.weight"]),
                    ]
                )
        return torch.cat(result, dim=1)

    def sample(
        self, path: Path, rng: np.random.Generator, limit: int, block: int
    ) -> tuple[Tensor, Tensor] | None:
        with safe_open(str(path), framework="pt") as handle:
            layers = json.loads((handle.metadata() or {}).get("capture_ids", "[]"))
            if not set(self.layers).issubset(layers) or len(set(layers)) != len(layers):
                raise ValueError(
                    f"{path.name}: expected capture_ids containing {self.layers}"
                )
            ids, mask = handle.get_tensor("token_ids"), handle.get_tensor("loss_mask")
            states = handle.get_tensor("aux_hidden_states")
            if (
                ids.ndim != 1
                or mask.shape != ids.shape
                or states.ndim != 3
                or (states.shape[:2] != (len(ids), len(layers)))
            ):
                raise ValueError(
                    f"{path.name}: inconsistent token, mask or capture shape"
                )
            valid = valid_anchors(mask, block)
            if not len(valid):
                return None
            indices = rng.choice(len(valid), min(limit, len(valid)), replace=False)
            a = valid[indices]
            prev = {
                i: states[a - 1, layers.index(i)].to(self.device) for i in self.layers
            }
            x = self.features(ids[a].long().to(self.device), prev)
            rows = a[:, None] + torch.arange(block)
            y = states[rows, layers.index(self.layers[1])].to(self.device)
            return x, y


def batches(
    reader: FeatureReader, args: argparse.Namespace
) -> Iterator[tuple[Tensor, Tensor]]:
    rng = np.random.default_rng(args.seed)
    files = sorted(args.captures.glob("*.safetensors"))
    if not files:
        raise ValueError("No .safetensors captures in the training directory")
    for index in rng.choice(len(files), min(args.documents, len(files)), replace=False):
        batch = reader.sample(files[index], rng, args.anchors, args.block_size)
        if batch is not None:
            yield batch


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local Qwen3.5 model directory")
    parser.add_argument(
        "--captures", required=True, type=Path, help="Training split only"
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="New .pt file for --lift-init"
    )
    parser.add_argument("--documents", type=int, default=1200)
    parser.add_argument("--anchors", type=int, default=192, help="Maximum per document")
    parser.add_argument("--rank", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output.suffix != ".pt" or args.output.exists():
        parser.error("Use a new .pt file for --output")
    if min(args.documents, args.anchors, args.rank) <= 0 or args.block_size < 2:
        parser.error(
            "Need positive sample sizes and rank, and a block size of at least 2"
        )
    reader = FeatureReader(args.model, args.device)
    result = fit_lift(batches(reader, args), args.rank)
    weights = {key: tensor.cpu() for key, tensor in result.items()}
    weights["E"], weights["D"] = weights["E"].bfloat16(), weights["D"].bfloat16()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        torch.save(
            dict(weights, features=feature_names(reader.depth), rank=args.rank), f
        )


if __name__ == "__main__":
    main()
