# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Capture decoder inputs and next-token argmax labels from a local Qwen target."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, ExitStack, nullcontext
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn, Tensor

from ._io import fresh_output, json_rows, local_directory, Row
from .regen_filter import keep, validate


@contextmanager
def _torch_only() -> Iterator[None]:
    # Transformers binds optional GDN kernels when importing the decoder, before
    # it knows the device. On CPU let it select its own PyTorch implementations.
    extensions = ("fla", "causal_conv1d")
    if any(sys.modules.get(name) is not None for name in extensions):
        raise RuntimeError(
            "GPU kernels already imported. Run python -m linear_spec.data.capture "
            "--device cpu in a fresh process without preloading GPU extensions."
        )
    missing = [name for name in extensions if name not in sys.modules]
    try:
        for name in missing:
            sys.modules[name] = None
        yield
    finally:
        for name in missing:
            sys.modules.pop(name, None)


def load_target(directory: Path, device: str) -> nn.Module:
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    with _torch_only() if device == "cpu" else nullcontext():
        return _load_qwen(directory, device)


def _load_qwen(directory: Path, device: str) -> nn.Module:
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    loader = (
        AutoModelForImageTextToText
        if "vision_config" in config
        else AutoModelForCausalLM
    )
    model = loader.from_pretrained(
        str(directory),
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.float32 if device == "cpu" else torch.bfloat16,
    )
    return model.eval().to(device)


def _argmax(head: nn.Module, hidden: Tensor, chunk_size: int) -> Tensor:
    # A full [T, vocab_size] logit matrix can be larger than the target itself.
    labels = []
    for chunk in hidden.split(chunk_size):
        values, indices = head(chunk).max(dim=-1)
        if not torch.isfinite(values).all():
            raise ValueError("Non-finite target predictions")
        labels.append(indices.cpu())
    return torch.cat(labels)


@torch.inference_mode()
def capture_document(
    model: nn.Module,
    row: Row,
    ids: Sequence[int],
    *,
    seq_length: int = 8192,
    chunk_size: int = 512,
) -> dict[str, Tensor]:
    """Teacher-force one complete document. The loss mask indexes tokens, not logits."""
    validate(row)
    if reason := keep(row, seq_length):
        raise ValueError(f"Cannot capture row ({reason}); filter the input first")
    decoder = getattr(model.model, "language_model", model.model)
    layers = decoder.layers
    if not ids or len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= len(layers):
        raise ValueError(f"Expected distinct layer IDs in [0, {len(layers)})")
    if max(row["input_ids"]) >= decoder.embed_tokens.num_embeddings:
        raise ValueError("Token ID outside target vocabulary")
    tokens = torch.tensor(row["input_ids"], dtype=torch.long)
    inputs: dict[nn.Module, Tensor] = {}

    def record(layer: nn.Module, args: tuple, kwargs: dict) -> None:
        hidden = args[0] if args else kwargs["hidden_states"]
        inputs[layer] = hidden[0].to(device="cpu", dtype=torch.bfloat16, copy=True)

    # The final decoder output is normalized, unlike the layer inputs.
    with ExitStack() as stack:
        for i in ids:
            hook = layers[i].register_forward_pre_hook(record, with_kwargs=True)
            stack.callback(hook.remove)
        output = decoder(
            input_ids=tokens[None].to(decoder.embed_tokens.weight.device),
            use_cache=False,
            return_dict=True,
        )
    aux = torch.stack([inputs[layers[i]] for i in ids], dim=1)
    labels = _argmax(model.lm_head, output.last_hidden_state[0], chunk_size)
    if aux.shape[:2] != (len(tokens), len(ids)) or labels.shape != tokens.shape:
        raise ValueError("Target outputs are not aligned with the input sequence")
    if not torch.isfinite(aux).all():
        raise ValueError("Non-finite decoder inputs")
    return {
        "token_ids": tokens,
        "loss_mask": torch.tensor(row["loss_mask"], dtype=torch.long),
        "aux_hidden_states": aux,
        "target_ids": labels,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Filtered JSONL")
    parser.add_argument(
        "--output", type=Path, required=True, help="New training directory"
    )
    parser.add_argument("--model", type=local_directory, required=True)
    parser.add_argument(
        "--ids", type=int, nargs="+", required=True, help="Ordered layer IDs"
    )
    parser.add_argument("--seq-length", type=int, default=8192)
    parser.add_argument(
        "--chunk-size", type=int, default=512, help="LM-head rows per call"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    if args.seq_length < 1 or args.chunk_size < 1:
        parser.error("--seq-length and --chunk-size must be positive")

    metadata = {"capture_ids": json.dumps(args.ids)}
    with fresh_output(args.output) as directory:
        directory.mkdir()
        model = None
        count = 0
        for i, row in enumerate(json_rows([args.input])):
            if model is None:
                model = load_target(args.model, args.device)
            try:
                tensors = capture_document(
                    model,
                    row,
                    args.ids,
                    seq_length=args.seq_length,
                    chunk_size=args.chunk_size,
                )
            except ValueError as exc:
                raise ValueError(f"{args.input}, document {i}: {exc}") from exc
            save_file(tensors, directory / f"hs_{i}.safetensors", metadata=metadata)
            count += 1
        if not count:
            raise ValueError("No documents to capture")
    print(json.dumps({"documents": count, "capture_ids": args.ids}))


if __name__ == "__main__":
    main()
