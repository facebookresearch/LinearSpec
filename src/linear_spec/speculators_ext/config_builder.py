# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Build a full-vocabulary drafter from the text config of a local verifier."""

from __future__ import annotations

from pathlib import Path

from speculators.models.dflash.core import DFlashDraftModel
from speculators.train.cli import create_transformer_layer_config, resolve_mask_token_id

from ..target_model import checkpoint
from .model import LinearSpecConfig


def build_config(
    verifier: str,
    target_layer_ids: list[int],
    gdn_layers: list[int],
    state_layer_map: list[int],
    num_layers: int,
    block_size: int = 16,
    sliding_window: int = 4096,
    num_attention_heads: int | None = None,
    num_key_value_heads: int | None = None,
    head_dim: int | None = None,
    mask_token_id: int | None = None,
    draft_attn_impl: str = "simple_flex_attention",
    **options: object,
) -> LinearSpecConfig:
    """Use Speculators' Qwen3 draft builder, with the paper's attention geometry."""
    verifier = str(Path(verifier).resolve(strict=True))
    raw = checkpoint.text_config(verifier)
    if raw.get("model_type") != "qwen3_5_text":
        raise ValueError("Expected a dense Qwen3.5 text config")
    if gdn_layers or state_layer_map:
        raise ValueError("The GDN layers are continuations, not new decoder layers")
    if block_size < 2 or num_layers < 0 or not target_layer_ids:
        raise ValueError("Invalid block size, layer count or capture list")
    if len(set(target_layer_ids)) != len(target_layer_ids) or any(
        not 0 <= i < raw["num_hidden_layers"] for i in target_layer_ids
    ):
        raise ValueError(f"Invalid captured layer ids: {target_layer_ids}")
    layer_config = create_transformer_layer_config(
        verifier_name_or_path=verifier,
        num_layers=num_layers,
        draft_arch="qwen3",
        hidden_act=None,
        sliding_window=sliding_window,
        full_attention_indices=[num_layers - 1] if num_layers else [],
    )
    if num_attention_heads is not None:
        layer_config.num_attention_heads = num_attention_heads
    if num_key_value_heads is not None:
        layer_config.num_key_value_heads = num_key_value_heads
    if layer_config.num_attention_heads % layer_config.num_key_value_heads:
        raise ValueError("Query heads must be a multiple of KV heads")
    if head_dim is not None and head_dim != layer_config.head_dim:
        layer_config.head_dim = head_dim
        # For text all rotary axes have the same position. The verifier's
        # section lengths no longer apply after changing the head width.
        rope = layer_config.rope_parameters
        if isinstance(rope, dict):
            layer_config.rope_parameters = {
                k: v for k, v in rope.items() if k != "mrope_section"
            }
    mask = resolve_mask_token_id(verifier, layer_config.vocab_size, mask_token_id)
    if not 0 <= mask < layer_config.vocab_size:
        raise ValueError("Mask token is outside the verifier's embedding table")
    base = DFlashDraftModel._build_base_config_kwargs(
        "linear_spec",
        layer_config,
        verifier_name_or_path=verifier,
        target_layer_ids=target_layer_ids,
        draft_vocab_size=layer_config.vocab_size,
        block_size=block_size,
        mask_token_id=mask,
        draft_attn_impl=draft_attn_impl,
    )
    dims = checkpoint.linear_dims(verifier)
    return LinearSpecConfig(
        **base,
        target_gdn={
            "num_k_heads": dims.num_k_heads,
            "num_v_heads": dims.num_v_heads,
            "head_k_dim": dims.head_k_dim,
            "head_v_dim": dims.head_v_dim,
            "conv_kernel": dims.conv_kernel,
        },
        **options,
    )
