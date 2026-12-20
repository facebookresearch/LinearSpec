# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Tiny random Qwen3.5 text model and its own layer-input captures."""

from __future__ import annotations

import inspect
import json
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file


@pytest.fixture(scope="module")
def verifier(tmp_path_factory):
    pytest.importorskip("transformers")
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    torch.manual_seed(5)
    path = tmp_path_factory.mktemp("verifier")
    config = Qwen3_5TextConfig(
        num_hidden_layers=24,
        hidden_size=32,
        intermediate_size=64,
        vocab_size=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        max_position_embeddings=256,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "mrope_section": [2, 1, 1],
            "partial_rotary_factor": 0.5,
        },
        tie_word_embeddings=True,
    )
    config._attn_implementation = "eager"
    target = Qwen3_5TextModel(config).eval()
    config.save_pretrained(path)
    save_file(
        {f"model.{k}": v for k, v in target.state_dict().items()},
        path / "model.safetensors",
    )
    tokens = torch.tensor([[3, 5, 7, 11, 3, 5, 7, 11] * 5])
    # Use Transformers' own PyTorch reference even when CUDA-only FLA is installed.
    with (
        torch.no_grad(),
        patch.object(
            qwen,
            "torch_chunk_gated_delta_rule",
            inspect.unwrap(qwen.torch_chunk_gated_delta_rule),
        ),
        patch.object(qwen, "causal_conv1d_fn", inspect.unwrap(qwen.causal_conv1d_fn)),
    ):
        out = target(input_ids=tokens, use_cache=False, output_hidden_states=True)
        labels = (out.last_hidden_state @ target.embed_tokens.weight.T).argmax(-1)
    return path, tokens, labels, out.hidden_states


@pytest.fixture
def captures(verifier, tmp_path):
    layers = list(range(19, 24))
    folder = tmp_path / "captures"
    folder.mkdir()
    path = folder / "hs_0.safetensors"
    _, ids, labels, states = verifier
    save_file(
        {
            "token_ids": ids[0],
            "loss_mask": torch.ones_like(ids[0]),
            "aux_hidden_states": torch.stack(
                [states[i][0] for i in layers], dim=1
            ).bfloat16(),
            "target_ids": labels[0],
        },
        path,
        metadata={"capture_ids": json.dumps(layers)},
    )
    return folder
