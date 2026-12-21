# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Opt-in DSpark training: recipe, teacher forcing, V3 reduction and gradients."""

from pathlib import Path

import pytest
import torch
from torch import nn

from linear_spec.speculators_ext import dspark_loss

ARMS = Path(__file__).resolve().parents[2] / "configs/e3/arms.json"


@pytest.mark.parametrize(
    "size,depth,width", [("2b", 24, 2048), ("4b", 32, 2560), ("9b", 32, 4096)]
)
def test_dspark_is_opt_in(tmp_path, size, depth, width):
    pytest.importorskip("speculators")
    from transformers import Qwen3_5TextConfig

    from linear_spec.speculators_ext.arms import config_for_arm
    from linear_spec.speculators_ext.model import LinearSpecDraftModel
    from linear_spec.speculators_ext.paper_loss import paper_version
    from linear_spec.speculators_ext.train import _configure_backend

    Qwen3_5TextConfig(num_hidden_layers=depth, hidden_size=width).save_pretrained(
        tmp_path
    )
    config = config_for_arm(str(tmp_path), ARMS, f"dspark-{size}", mask_token_id=3)
    assert dspark_loss.is_dspark_recipe(config)
    assert paper_version(config) is None
    # A saved draft is selected by its geometry, not an alias or its path.
    config.save_pretrained(str(tmp_path / "draft"))
    restored = type(config).from_pretrained(
        str(tmp_path / "draft"), local_files_only=True
    )
    assert dspark_loss.is_dspark_recipe(restored)
    for change in (
        {"markov_head": "none"},
        {"markov_head": "gdn"},
        {"markov_rank": 32},
        {"markov_pointer": True},
        {"aux_hidden_state_layer_ids": [2, 6]},
        {"sample_from_anchor": True},
        {"sliding_window_non_causal": True},
        {"block_size": 8},
    ):
        assert not dspark_loss.is_dspark_recipe(config.model_copy(update=change))
    with torch.device("meta"):
        model = LinearSpecDraftModel(config)
    selected = _configure_backend(model, backend="auto", device="cuda", ce_rows=None)
    assert (selected.backend, selected.ce_rows) == ("reference", 256)
    # An explicit selection must reach the DSpark hardware guard, not silently
    # return the reference backend or treat 4B as a LinearSpec V2 draft.
    with pytest.raises(ValueError, match="native BF16 CUDA"):
        _configure_backend(model, backend="paper", device="cuda", ce_rows=32)
    assert model._paper_version is None


def test_short_flex_queries_do_not_increase_the_anchor_budget():
    from types import SimpleNamespace
    from unittest.mock import Mock

    model = SimpleNamespace(
        block_size=16,
        sliding_window=4096,
        _create_attention_mask=Mock(side_effect=["full", "sliding"]),
    )
    docs = torch.zeros(1, 128, dtype=torch.long)
    anchors = torch.tensor([28, 50, 0, 0])
    valid = torch.tensor([True, True, False, False])
    full, sliding, padded, keep = dspark_loss.pad_short_queries(
        model, docs, anchors, valid
    )
    assert (full, sliding) == ("full", "sliding")
    assert padded.tolist() == [28, 50, 0, 0, 28, 28, 28, 28]
    assert keep.tolist() == [True, True] + [False] * 6
    assert all(
        call.args[2] is padded for call in model._create_attention_mask.call_args_list
    )
    assert model._create_attention_mask.call_args.kwargs == {"sliding_window": 4096}


def test_no_fallback_or_partial_blocks():
    h, low = torch.randn(1, 16, 8), torch.randn(1, 16, 4)
    head = nn.Linear(8, 10, bias=False).requires_grad_(False)
    w2 = nn.Linear(4, 10, bias=False)
    target = torch.arange(16)[None] % 10
    args = h, head, target, target != 0, 16
    for rows in (0, -16, 24):
        with pytest.raises(ValueError, match="multiples of 16"):
            dspark_loss.compute_dspark_loss(*args, rows=rows, low=low, low_head=w2)
    with pytest.raises(ValueError, match="Markov"):
        dspark_loss.compute_dspark_loss(*args, low=None, low_head=w2)
    with pytest.raises(ValueError, match="aligned"):
        dspark_loss.compute_dspark_loss(*args, low=low[:, :-1], low_head=w2)
    with pytest.raises(ValueError, match="CUDA with BF16"):
        dspark_loss.compute_dspark_loss(*args, low=low, low_head=w2)
    head.requires_grad_(True)
    with pytest.raises(ValueError, match="frozen"):
        dspark_loss.compute_dspark_loss(*args, low=low, low_head=w2)


@pytest.mark.parametrize("count,expected", [(13, [13]), (8200, [4096, 3])])
def test_online_targets_reuse_overlapping_positions(count, expected):
    last = torch.randn(1, 4099, 8)
    positions = torch.arange(count) * 7 % last.size(1)
    norm, head = nn.LayerNorm(8), nn.Linear(8, 23, bias=False)
    sizes = []
    with head.register_forward_pre_hook(lambda _, args: sizes.append(len(args[0]))):
        actual = dspark_loss.verifier_argmax(last, positions, norm, head)
    assert sizes == expected
    torch.testing.assert_close(actual, head(norm(last)).argmax(-1)[:, positions])


def test_teacher_forcing_and_checkpoint_boundary(verifier, monkeypatch):
    pytest.importorskip("speculators")
    from speculators.models.dflash import core

    from linear_spec.speculators_ext.config_builder import build_config
    from linear_spec.speculators_ext.model import LinearSpecDraftModel

    directory, tokens, labels, states = verifier
    layers = [2, 5, 8]
    config = build_config(
        str(directory),
        layers,
        [],
        [],
        2,
        mask_token_id=63,
        draft_attn_impl="eager",
        slot_embedding=False,
        markov_head="vanilla",
        markov_rank=256,
    )
    model = LinearSpecDraftModel(config).train()
    model.load_verifier_weights()
    with pytest.raises(ValueError, match="DSpark recipe"):
        model.enable_dspark_training()
    keys = set(model.state_dict())
    # Stop at the CUDA boundary. No replacement CE is used on CPU.
    monkeypatch.setattr(model, "_paper_version", "dspark-v3")
    model.gradient_checkpointing_enable()
    assert all(layer.gradient_checkpointing for layer in model.layers)
    anchors = torch.tensor([0, 7, 12])
    valid = torch.tensor([True, True, False])
    monkeypatch.setattr(core, "select_anchors", lambda *a, **kw: (anchors, valid))
    mask = torch.ones_like(tokens, dtype=torch.bool)
    mask[:, [3, 12]] = False
    indices = anchors[:, None] + torch.arange(16)
    expected_mask = mask[0, indices] & valid[:, None]
    expected_mask[:, 0] = False
    previous = indices - 1
    previous[:, 0] = anchors
    # Distinguish W1 rows even if an initializer changes to zeros.
    with torch.no_grad():
        model.markov.markov_w1.weight.normal_()

    class ReachedKernel(Exception):
        pass

    def inspect(h, head, y, m, block, *, low, low_head, rows, dpace_alpha):
        assert head is model.lm_head and not head.weight.requires_grad
        assert low_head is model.markov.markov_w2
        assert (block, rows, dpace_alpha) == (16, 2048, 0.5)
        assert h.requires_grad and low.requires_grad
        assert low.dtype == low_head.weight.dtype
        torch.testing.assert_close(m.view(-1, 16), expected_mask)
        torch.testing.assert_close(
            y.view(-1, 16), labels[0, (indices - 1) % tokens.size(1)]
        )
        torch.testing.assert_close(
            low[0], model.markov.markov_w1(tokens[0, previous.flatten()])
        )
        raise ReachedKernel

    monkeypatch.setattr(dspark_loss, "compute_dspark_loss", inspect)
    with pytest.raises(ReachedKernel):
        model(
            hidden_states=torch.cat([states[i] for i in layers], dim=-1),
            input_ids=tokens,
            target_ids=labels,
            loss_mask=mask,
            document_ids=torch.zeros_like(tokens),
            max_anchors=len(anchors),
        )
    model.gradient_checkpointing_disable()
    assert not any(layer.gradient_checkpointing for layer in model.layers)
    assert set(model.state_dict()) == keys


def test_per_slot_and_accepted_prefix_counts():
    pytest.importorskip("speculators")
    mask = torch.arange(48)[None] % 16 != 0
    mask[:, 32:] = False
    target = torch.zeros_like(mask, dtype=torch.long)
    pred = target.clone()
    pred[:, [2, 19]] = 1  # one and two accepted proposals before a miss
    metrics = dspark_loss._metrics(
        torch.tensor(1.0, requires_grad=True), pred, target, mask, 16
    )
    assert not metrics["loss_sum"].requires_grad
    assert "position_0_acc_sum" not in metrics
    assert metrics["position_1_acc_sum"] == metrics["position_1_acc_total"] == 2
    assert metrics["position_2_acc_sum"] == metrics["position_3_acc_sum"] == 1
    assert metrics["full_acc_sum"] == 28 and metrics["full_acc_total"] == 30
    # One known anchor per valid block, plus the consecutive accepted proposals.
    assert metrics["eal_sum"] == 5 and metrics["eal_total"] == 2


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not torch.cuda.is_bf16_supported(including_emulation=False),
    reason="DSpark V3 needs native BF16 CUDA",
)
def test_v3_matches_dense_markov_head_and_gradients():
    pytest.importorskip("speculators")
    from linear_spec.speculators_ext.label_loss import compute_metrics_from_hidden

    torch.manual_seed(33)
    vocab = 2081  # exercise the final partial Triton tile
    h = torch.randn(1, 48, 128, device="cuda", requires_grad=True)
    head = nn.Linear(128, vocab, device="cuda", bias=False).requires_grad_(False)
    w1 = nn.Embedding(vocab, 256, device="cuda")
    w2 = nn.Linear(256, vocab, device="cuda", bias=False)
    prev = torch.randint(vocab, (1, 48), device="cuda")
    prev[:, 1::16] = 7  # one W1 row receives gradients from both chunks
    mask = torch.arange(48, device="cuda")[None] % 16 != 0
    mask[:, [4, 13, 21, 43]] = False
    targets = torch.randint(vocab, (1, 48), device="cuda")
    targets[0, 1], targets[0, 33] = 2048, vocab - 1
    with torch.no_grad():
        h[0, 1] = 64 * head.weight[2048]
    args = h, head, targets, mask, 16
    inputs = h, w1.weight, w2.weight
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ref, expected = compute_metrics_from_hidden(
            *args, low=w1(prev), low_head=w2, rows=32
        )
        loss, metrics = dspark_loss.compute_dspark_loss(
            *args, low=w1(prev), low_head=w2, rows=32
        )
    torch.testing.assert_close(loss, ref, atol=1e-6, rtol=1e-5)
    for key in ("full_acc_sum", "full_acc_total"):
        torch.testing.assert_close(metrics[key], expected[key].float(), atol=0, rtol=0)
    assert 0 < metrics["full_acc_sum"] < metrics["full_acc_total"]
    actual = torch.autograd.grad(loss * 0.25, inputs)
    reference = torch.autograd.grad(ref * 0.25, inputs)
    for grad, want in zip(actual, reference, strict=True):
        assert grad.norm() > 0
        torch.testing.assert_close(grad, want, rtol=0.015, atol=1e-6)
    assert not actual[0][~mask].any() and actual[0][:, 32:].norm() > 0
    assert actual[1][7].norm() > 0 and actual[2][-1].norm() > 0
    targets[0, 0] = -100
    with (
        torch.autocast("cuda", dtype=torch.bfloat16),
        pytest.raises(ValueError, match="target IDs"),
    ):
        dspark_loss.compute_dspark_loss(*args, low=w1(prev), low_head=w2)
