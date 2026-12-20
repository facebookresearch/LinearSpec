# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Capture one image-conditioned Qwen3.5 response per local JSONL row."""

from __future__ import annotations

import argparse
import base64
import json
from collections.abc import Iterable, Sequence
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from typing import Any, TYPE_CHECKING

from ._io import fresh_output, json_output, json_rows, local_directory, Row, write_row

if TYPE_CHECKING:
    from PIL import Image
    from torch import nn, Tensor

_IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"


def _plain_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected a nonempty {name} string")
    if any(marker in value for marker in ("<|", "<think>", "</think>")):
        raise ValueError(f"Supply plain {name} text without Qwen control tokens")
    return value


def render_prompt(prompt: str, image_count: int) -> str:
    """One Qwen3.5 user turn followed by a non-thinking generation prefix."""
    prompt = _plain_text(prompt, "prompt")
    return (
        f"<|im_start|>user\n{_IMAGE * image_count}{prompt}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def image_files(row: Row, base: Path) -> list[Path]:
    """Resolve a manifest's ordered list of files relative to the manifest."""
    names = row.get("images")
    if not isinstance(names, list) or not names:
        raise ValueError("Expected a nonempty images list")
    paths = []
    for name in names:
        if (
            not isinstance(name, str)
            or not name.strip()
            or "://" in name
            or name.lower().startswith(("data:", "file:"))
        ):
            raise ValueError("Expected a local image path, not a URL or media object")
        path = base / name
        if not path.is_file():
            raise ValueError(f"Expected a local image file: {path}")
        paths.append(path)
    return paths


def _decode(data: bytes) -> tuple[str, Image.Image]:
    from PIL import Image

    try:
        with Image.open(BytesIO(data), formats=("PNG", "JPEG")) as image:
            if getattr(image, "is_animated", False):
                raise ValueError("Animated images are not supported")
            return image.format.lower(), image.convert("RGB")
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Expected a decodable PNG or JPEG image") from exc


def benchmark_row(key: str, prompt: str, images: Sequence[bytes] = ()) -> Row:
    """Inline the original image bytes in prompt order, never file paths."""
    row: Row = {"id": key, "text": render_prompt(prompt, len(images))}
    if images:
        urls = []
        for data in images:
            kind, _ = _decode(data)
            payload = base64.b64encode(data).decode("ascii")
            urls.append(f"data:image/{kind};base64,{payload}")
        row["image_data"] = urls
    return row


def write_prompts(output: Path, rows: Iterable[Row]) -> None:
    """Validate against the benchmark client without contacting a server."""
    from ..eval.benchmark import request_body

    seen = set()
    with json_output(output) as stream:
        for row in rows:
            key = row["id"]
            if not isinstance(key, str) or not key.strip() or key in seen:
                raise ValueError("Expected unique nonempty string ids")
            seen.add(key)
            request_body(row, limit=1)
            write_row(stream, row)
        if not seen:
            raise ValueError("No prompts to write")
    print(json.dumps({"prompts": len(seen), "output": str(output)}))


def capture_document(
    model: nn.Module,
    processor: Any,
    row: Row,
    ids: Sequence[int],
    *,
    base: Path,
    seq_length: int = 8192,
    chunk_size: int = 512,
    min_response_tokens: int = 17,
) -> dict[str, Tensor]:
    """Run the vision tower and decoder, supervising only the terminal text."""
    import torch

    from .capture import _argmax

    if model.config.model_type != "qwen3_5":
        raise ValueError("Expected a dense Qwen3.5 vision-language target")
    if min(seq_length, chunk_size, min_response_tokens) < 1:
        raise ValueError("Token limits and chunk size must be positive")
    decoder = model.model.language_model
    layers = decoder.layers
    if not ids or len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= len(layers):
        raise ValueError(f"Expected distinct layer IDs in [0, {len(layers)})")

    if row.keys() - {"images", "prompt", "response", "id"}:
        raise ValueError("Provide only images, prompt, response and optional id")
    paths = image_files(row, base)
    prefix = render_prompt(row.get("prompt"), len(paths))
    response = _plain_text(row.get("response"), "response")
    # Encode the response independently: a token spanning the prompt boundary
    # would change the prefill seen at generation time and shift the mask.
    answer = processor.tokenizer.encode(response, add_special_tokens=False)
    if len(answer) < min_response_tokens:
        raise ValueError(f"Expected at least {min_response_tokens} response tokens")
    features = processor(
        text=prefix,
        images=[_decode(path.read_bytes())[1] for path in paths],
        add_special_tokens=False,
        return_tensors="pt",
    )
    required = {"input_ids", "pixel_values", "image_grid_thw", "mm_token_type_ids"}
    if missing := required.difference(features):
        raise ValueError(f"Qwen3.5 processor did not return {sorted(missing)}")
    prompt_ids = features.input_ids[0]
    tokens = torch.cat([prompt_ids, torch.tensor(answer)]).long()
    total = tokens.numel()
    if total > seq_length:
        raise ValueError(f"Expanded sequence has {total} tokens, limit is {seq_length}")
    if tokens.min() < 0 or tokens.max() >= decoder.embed_tokens.num_embeddings:
        raise ValueError("Token ID outside target vocabulary")
    mask = torch.zeros_like(tokens)
    mask[len(prompt_ids) :] = 1
    types = torch.zeros_like(tokens)
    types[: len(prompt_ids)] = features.mm_token_type_ids[0]
    grid = features.image_grid_thw.long()
    image_tokens = tokens == model.config.image_token_id
    merge = model.config.vision_config.spatial_merge_size
    if (
        grid.shape != (len(paths), 3)
        or not torch.equal(types, image_tokens.long())
        or image_tokens.sum() * merge**2 != grid.prod(dim=1).sum()
    ):
        raise ValueError("Processor and target disagree on image tokens or grids")

    inputs: dict[nn.Module, Tensor] = {}

    def record(layer: nn.Module, args: tuple, kwargs: dict) -> None:
        hidden = args[0] if args else kwargs["hidden_states"]
        inputs[layer] = hidden[0].to(device="cpu", dtype=torch.bfloat16, copy=True)

    device = decoder.embed_tokens.weight.device
    with torch.inference_mode():
        # Save exactly the three axes used in this forward pass. No padding,
        # packed documents or cached generation state enter this calculation.
        positions, delta = model.model.get_rope_index(
            input_ids=tokens[None], mm_token_type_ids=types[None], image_grid_thw=grid
        )
        with ExitStack() as stack:
            for i in ids:
                stack.enter_context(
                    layers[i].register_forward_pre_hook(record, with_kwargs=True)
                )
            output = model.model(
                input_ids=tokens[None].to(device),
                pixel_values=features.pixel_values.to(device),
                image_grid_thw=grid.to(device),
                mm_token_type_ids=types[None].to(device),
                position_ids=positions.to(device),
                use_cache=False,
                return_dict=True,
            )
        labels = _argmax(model.lm_head, output.last_hidden_state[0], chunk_size)
    aux = torch.stack([inputs[layers[i]] for i in ids], dim=1)
    if aux.shape[:2] != (total, len(ids)) or labels.shape != tokens.shape:
        raise ValueError("Target outputs are not aligned with the expanded sequence")
    if not torch.isfinite(aux).all():
        raise ValueError("Non-finite decoder inputs")
    return {
        "token_ids": tokens,
        "loss_mask": mask,
        "target_ids": labels,
        "aux_hidden_states": aux,
        "mrope_positions": positions[:, 0].contiguous(),
        "mrope_position_delta": delta.reshape(1).long(),
        "image_grid_thw": grid,
    }


def main(argv: Sequence[str] | None = None) -> None:
    from safetensors.torch import save_file

    from .capture import load_target

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, required=True, help="Local image/response JSONL"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New capture directory"
    )
    parser.add_argument("--model", type=local_directory, required=True)
    parser.add_argument(
        "--ids", type=int, nargs="+", required=True, help="Ordered decoder layer IDs"
    )
    parser.add_argument("--seq-length", type=int, default=8192)
    parser.add_argument("--min-response-tokens", type=int, default=17)
    parser.add_argument(
        "--chunk-size", type=int, default=512, help="LM-head rows per call"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    if min(args.seq_length, args.min_response_tokens, args.chunk_size) < 1:
        parser.error("Token limits and chunk size must be positive")

    metadata = {"capture_ids": json.dumps(args.ids), "modality": "image"}
    with fresh_output(args.output) as directory:
        directory.mkdir()
        count = 0
        for i, row in enumerate(json_rows([args.input])):
            if i == 0:
                model = load_target(args.model, args.device)
                from transformers import AutoProcessor

                processor = AutoProcessor.from_pretrained(
                    str(args.model), local_files_only=True, trust_remote_code=False
                )
            try:
                tensors = capture_document(
                    model,
                    processor,
                    row,
                    args.ids,
                    base=args.input.parent,
                    seq_length=args.seq_length,
                    chunk_size=args.chunk_size,
                    min_response_tokens=args.min_response_tokens,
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
