# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Select a draft mask from a local text tokenizer, without a vision processor."""

from __future__ import annotations

import warnings
from pathlib import Path


def resolve_mask_token_id(
    verifier: str | Path,
    vocab_size: int,
    override: int | None = None,
    *,
    require_tokenizer: bool = False,
) -> int:
    """Use the same ID for preflight and training, without modifying the target."""
    if override is not None and not 0 <= override < vocab_size:
        raise ValueError("--mask-token-id is outside the target vocabulary")
    if override is not None and not require_tokenizer:
        return override

    # AutoTokenizer can construct a one-token Qwen placeholder from config.json
    # alone. A tokenizer config is not evidence of a usable vocabulary.
    directory = Path(verifier)
    message = (
        f"Cannot load a local text tokenizer from {directory}. Supply a complete "
        "tokenizer export with tokenizer.json, or pass --mask-token-id and omit --prompt."
    )
    if not (directory / "tokenizer.json").is_file() and not all(
        (directory / name).is_file() for name in ("vocab.json", "merges.txt")
    ):
        raise ValueError(message)

    from transformers import AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            str(directory), local_files_only=True, trust_remote_code=False
        )
    except Exception as exc:
        # The tokenizer backend may raise a native deserialization exception.
        raise ValueError(message) from exc
    if tokenizer.vocab_size < 2:
        raise ValueError(message)
    if override is not None:
        return override

    # Preserve the training convention: an existing mask, then a spare row in
    # the frozen embedding table. Register the token in memory only.
    if tokenizer.mask_token_id is None and len(tokenizer) < vocab_size:
        tokenizer.add_special_tokens({"mask_token": "<|MASK|>"})
    mask = tokenizer.mask_token_id
    if mask is not None:
        if not 0 <= mask < vocab_size:
            raise ValueError("Tokenizer mask ID is outside the target vocabulary")
        return mask

    for name in ("pad", "eos", "unk"):
        token = getattr(tokenizer, f"{name}_token_id", None)
        if token is not None and 0 <= token < vocab_size:
            warnings.warn(
                f"No mask token or spare embedding row; using {name} ID {token}. "
                "Set --mask-token-id to override it.",
                stacklevel=2,
            )
            return token
    raise ValueError("No in-vocabulary mask or fallback token; pass --mask-token-id")
