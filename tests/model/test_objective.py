# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Parity tests for the supervised objective and initial-state reconstruction."""

from __future__ import annotations

from importlib.util import find_spec

import pytest
import torch
import torch.nn.functional as F
from torch import nn

if find_spec("speculators") is None:
    pytest.skip("Requires the training environment", allow_module_level=True)

from speculators.losses import dpace_loss_decay
from speculators.losses.utils import _LOSS_REDUCTION_EPS

from linear_spec.speculators_ext.label_loss import compute_metrics_from_hidden
from linear_spec.target_model import checkpoint
from linear_spec.target_model.state_recompute import anchor_bundle, anchor_bundle_fast


def test_chunked_loss_and_gradients_match_dense_logits():
    torch.manual_seed(11)
    h = torch.randn(1, 12, 9, requires_grad=True)
    z = torch.randn(1, 12, 3, requires_grad=True)
    head = nn.Linear(9, 31, bias=False).requires_grad_(False)
    bias = nn.Linear(3, 31, bias=False)
    boost = torch.rand(1, 12, requires_grad=True)
    targets, successor = torch.randint(31, (2, 1, 12))
    mask = torch.tensor([[0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1]], dtype=torch.bool)
    loss, _ = compute_metrics_from_hidden(
        h,
        head,
        targets,
        mask,
        4,
        rows=5,
        low=z,
        low_head=bias,
        boost=(successor, boost),
    )
    logits = head(h) + bias(z)
    logits = logits.scatter_add(-1, successor[..., None], boost[..., None])
    ce = F.cross_entropy(logits[0], targets[0], reduction="none")[None] * mask
    weights = dpace_loss_decay(torch.arange(12)[None] % 4, mask, 4, 0.5, ce)
    reference = (ce * weights).sum() / (mask.sum() + _LOSS_REDUCTION_EPS)
    torch.testing.assert_close(loss, reference)
    inputs = [h, z, bias.weight, boost]
    torch.testing.assert_close(
        torch.autograd.grad(loss, inputs), torch.autograd.grad(reference, inputs)
    )


def test_prefix_reconstruction_resets_at_document_boundaries(verifier):
    weights = checkpoint.load_gdn_weights(str(verifier[0]), 20)
    x = torch.randn(77, weights.dims.hidden_size)
    cu = [0, 34, 77]
    anchors = [0, 1, 7, 8, 9, 33, 34, 35, 58, 76, 8]
    reference = anchor_bundle(weights, x, cu, anchors, chunk_size=8)
    actual = anchor_bundle_fast(
        weights, x, cu, torch.tensor(anchors), chunk_size=8, anchor_block=3
    )
    torch.testing.assert_close(actual.states, reference.states)
    torch.testing.assert_close(actual.conv_history, reference.conv_history)
    assert not actual.states[6].any()
    assert not actual.conv_history[6].any()
