# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Numerical parity of the paper's two CUDA CE paths with the reference loss."""

from __future__ import annotations

import inspect

import pytest
import torch
from torch import nn


def test_public_loss_import():
    """The entry point should import before selecting either training backend."""
    from linear_spec.speculators_ext.paper_loss import compute_paper_loss

    version = inspect.signature(compute_paper_loss).parameters["version"]
    assert version.kind == inspect.Parameter.KEYWORD_ONLY
    assert version.default is inspect.Parameter.empty


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not torch.cuda.is_bf16_supported(including_emulation=False),
    reason="Paper CE requires a CUDA device with bfloat16 support",
)
@pytest.mark.parametrize("version", ["v2", "v3"])
def test_paper_loss_and_scaled_gradients(version):
    pytest.importorskip("speculators")
    from linear_spec.speculators_ext.label_loss import compute_metrics_from_hidden
    from linear_spec.speculators_ext.paper_loss import compute_paper_loss

    torch.manual_seed(73)
    # Two blocks in the first chunk, one in the last. The last vocabulary
    # tile is also partial, and contains both a target and a pointer entry.
    length, block, vocab = 48, 16, 2081
    hidden = torch.randn(1, length, 128, device="cuda", requires_grad=True)
    low = torch.randn(1, length, 32, device="cuda", requires_grad=True)
    head = nn.Linear(128, vocab, bias=False, device="cuda").requires_grad_(False)
    low_head = nn.Linear(32, vocab, bias=False, device="cuda")
    pointer = torch.randint(vocab, (1, length), device="cuda")
    pointer[0, 1], pointer[0, 17], pointer[0, 33] = 2047, 2048, vocab - 1
    # The same weight row must accumulate contributions from both chunks.
    pointer[0, 2::block] = 0
    boost = (6 + torch.rand(1, length, device="cuda")).requires_grad_()
    slots = torch.arange(length, device="cuda")[None] % block
    mask = slots != 0
    mask[0, [4, 12, 22, 35, 46]] = False
    # Include hits and misses, plus masked hits that must not count as correct.
    targets = torch.where((slots % 3 == 1) | ~mask, pointer, (pointer + 1) % vocab)
    args = hidden, head, targets, mask, block
    options = {"rows": 32, "low": low, "low_head": low_head, "boost": (pointer, boost)}
    inputs = hidden, low, low_head.weight, boost

    with torch.autocast("cuda", dtype=torch.bfloat16):
        reference, expected = compute_metrics_from_hidden(*args, **options)
    # V2 applies the incoming scalar before rounding the logit gradients to
    # bf16; V3 applies it after the GEMMs. A power of two is exact in both.
    scale = 0.25
    expected_grads = torch.autograd.grad(reference * scale, inputs)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, metrics = compute_paper_loss(*args, version=version, **options)
    actual_grads = torch.autograd.grad(loss * scale, inputs)

    torch.testing.assert_close(loss, reference, rtol=1e-5, atol=1e-6)
    assert 0 < expected["full_acc_sum"] < mask.sum()
    for key in ("full_acc_sum", "full_acc_total", "loss_total"):
        torch.testing.assert_close(metrics[key], expected[key], rtol=0, atol=0)
    torch.testing.assert_close(
        metrics["loss_sum"], reference.detach(), rtol=1e-5, atol=1e-6
    )
    for name, actual, want in zip(
        ("hidden", "low", "low_head.weight", "boost"),
        actual_grads,
        expected_grads,
        strict=True,
    ):
        assert want.norm() > 0, name
        # The reference rounds the scatter gradient to bf16. The fused
        # pointer gradient may stay in fp32, and GEMM reductions can differ.
        torch.testing.assert_close(
            actual,
            want,
            rtol=0.015,
            atol=1e-6,
            msg=lambda m, label=name: f"{label}: {m}",
        )
        if name != "low_head.weight":
            assert not actual[~mask].any(), name
            assert actual[:, 32:].norm() > 0, name
    assert actual_grads[2][-1].norm() > 0
    assert actual_grads[3][0, 33] < 0 < actual_grads[3][0, 34]
