# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Short batches can be smaller than one FlexAttention tile on SM80."""

import copy
from importlib.util import find_spec
from unittest.mock import patch

import pytest
import torch

if find_spec("transformers") is None:
    pytest.skip("Requires Transformers", allow_module_level=True)

from transformers import Qwen3_5TextConfig

from linear_spec.models import target_top


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("length,count", [(122, 4), (256, 4), (122, 8)])
def test_small_cuda_attention_matches_cpu(length, count):
    torch.manual_seed(8)
    config = Qwen3_5TextConfig(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=256,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10_000_000.0,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
        },
    )
    ref = target_top.AttentionContinuation(config, 3)
    test = copy.deepcopy(ref).cuda()
    x = torch.randn(count, 16, 128, requires_grad=True)
    ctx = torch.randn(length, 128)
    anchors = torch.linspace(3, length - 17, count).long()
    docs = torch.zeros(length, dtype=torch.long)
    pos = torch.arange(length)
    slots = anchors[:, None] + torch.arange(16)
    args = ctx, anchors, docs, pos, slots
    expected = ref(x, *args)
    expected.square().mean().backward()
    batch = x.detach().cuda().requires_grad_(True)
    with (
        patch.object(
            target_top,
            "compiled_context_block_flex",
            side_effect=AssertionError("sub-tile shapes should use SDPA"),
        ),
        torch.autocast("cuda", dtype=torch.bfloat16),
    ):
        actual = test(batch, *(arg.cuda() for arg in args))
    actual.square().mean().backward()
    torch.testing.assert_close(actual.cpu(), expected, rtol=0.02, atol=0.02)
    torch.testing.assert_close(batch.grad.cpu(), x.grad, rtol=0.04, atol=3e-6)
