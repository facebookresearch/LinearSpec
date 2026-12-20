# Copyright (c) Meta Platforms, Inc. and affiliates.

from __future__ import annotations

import json
from importlib.util import find_spec
from pathlib import Path

import pytest
import torch

if find_spec("speculators") is None:
    pytest.skip("Requires the training environment", allow_module_level=True)

from linear_spec.speculators_ext.config_builder import build_config
from linear_spec.speculators_ext.model import LinearSpecDraftModel


ARMS = Path(__file__).resolve().parents[2] / "configs/e3/arms.json"
LINEAR = "tc20_0l_ftk_lr1_lag_mkg_tconv_ptr_r3_ml256q2_nh"


def _model(verifier, arm, tmp_path):
    spec = json.loads(ARMS.read_text())["arms"][arm]
    options = spec["options"]
    ids = spec["capture_ids"]
    if arm == LINEAR:
        # One 32-wide embedding, four 16-wide KV vectors and three
        # (2*8+2*8)-wide convolution inputs.
        d, rank = 192, 8
        lift = tmp_path / "lift.pt"
        torch.save(
            {
                "features": [
                    "emb",
                    "k19",
                    "v19",
                    "k23",
                    "v23",
                    "conv20",
                    "conv21",
                    "conv22",
                ],
                "E": torch.randn(d, rank) / d**0.5,
                "D": torch.randn(rank, 16 * 32) / rank**0.5,
                "c": torch.randn(16 * 32),
                "mx": torch.zeros(d),
                "sx": torch.ones(d),
            },
            lift,
        )
        options.update(top_lift_rank=rank, top_lift_init=str(lift), markov_rank=8)
    else:
        options.update(num_attention_heads=2, num_key_value_heads=1, head_dim=16)
    config = build_config(
        str(verifier[0]),
        ids,
        [],
        [],
        spec["num_layers"],
        mask_token_id=63,
        draft_attn_impl="eager",
        **options,
    )
    model = LinearSpecDraftModel(config)
    model.load_verifier_weights()
    return model


def _batch(model, verifier):
    _, tokens, labels, states = verifier
    return {
        "hidden_states": torch.cat([states[i] for i in model.target_layer_ids], dim=-1),
        "input_ids": tokens,
        "loss_mask": torch.ones_like(tokens),
        "document_ids": torch.zeros_like(tokens),
        "target_ids": labels,
        "max_anchors": 3,
    }


@pytest.mark.parametrize("arm", [LINEAR, "dflash_zlab_q2", "dspark_zlab_q2"])
def test_optimization_and_reload(verifier, arm, tmp_path):
    model = _model(verifier, arm, tmp_path)
    model.train()
    model.gradient_checkpointing_enable()
    batch = _batch(model, verifier)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=0.001
    )
    _, loss, metrics = model(**batch, ce_rows=7)
    assert loss.isfinite() and loss.item() > 0
    assert metrics["full_acc_total"] == 45
    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
        else:
            assert p.grad is None, name
    if arm == LINEAR:
        assert model.markov.pointer.scale.grad.abs().item() > 0
        assert model.top_lift_enc.weight.grad.norm().item() > 0
        assert not model.top[-1].layer.self_attn.k_proj.weight.requires_grad
    optimizer.step()
    model.eval()
    model.save_draft(tmp_path / "out")
    restored = LinearSpecDraftModel.from_pretrained(
        tmp_path / "out", verifier=str(verifier[0])
    )
    assert restored.config.top_lift_init is None
    with torch.no_grad():
        torch.manual_seed(1)
        before = model._backbone_forward(**batch, verifier_last_hidden_states=None)
        torch.manual_seed(1)
        after = restored._backbone_forward(**batch, verifier_last_hidden_states=None)
    torch.testing.assert_close(before[1], after[1])
    assert not before[3][:, ::16].any()
    assert torch.equal(before[2][:, 1:16], verifier[2][:, before[4][:15]])


@torch.no_grad()
def test_paper_feature_ignores_padded_anchors(verifier, tmp_path, monkeypatch):
    from linear_spec.speculators_ext import paper_loss
    from linear_spec.speculators_ext.model import _anchor_gap

    model = _model(verifier, LINEAR, tmp_path).train()
    batch = _batch(model, verifier)
    batch.pop("max_anchors")
    batch["loss_mask"].zero_()
    batch["loss_mask"][:, -17:] = 1  # Just one eligible anchor.
    _, _, reference = model(**batch, max_anchors=1)
    observed = []

    def record(hidden, *args, rows, version, **kwargs):
        observed.append((rows, version))
        return hidden.sum() * 0, {}

    # Exercise just the paper feature reduction and dispatch on CPU. The actual
    # fused kernels are tested separately on CUDA.
    monkeypatch.setattr(model, "_paper_version", "v3")
    monkeypatch.setattr(model, "_compiled_anchor_gap", _anchor_gap, raising=False)
    monkeypatch.setattr(paper_loss, "compute_paper_loss", record)
    _, _, padded = model(**batch, max_anchors=4)
    assert observed == [(2048, "v3")]
    torch.testing.assert_close(padded["top_feature_sum"], reference["top_feature_sum"])


def test_continuation_matches_qwen(verifier, tmp_path):
    """With true inputs, continuing the four copied layers must recover the target."""
    model = _model(verifier, LINEAR, tmp_path).eval()
    batch = _batch(model, verifier)
    states = verifier[3]
    docs = batch["document_ids"]
    anchors = torch.tensor([0, 1, 8, 18])
    rows = anchors[:, None] + torch.arange(16)
    bundles = model.target_bundles(batch["hidden_states"], docs, anchors)
    x = states[20][0, rows]
    for i, layer in enumerate(model.top[:3], start=20):
        b = bundles[i]
        x = layer(x, b.states, b.conv_history)
        torch.testing.assert_close(x, states[i + 1][0, rows], atol=2e-5, rtol=2e-4)
    x = model.top[-1](
        x, states[23][0], anchors, docs[0], torch.arange(docs.numel()), rows
    )
    torch.testing.assert_close(
        model.verifier_norm(x), states[-1][0, rows], atol=5e-5, rtol=2e-4
    )


def test_train_and_continue_local_files(verifier, captures, tmp_path):
    from linear_spec.speculators_ext.train import main
    from safetensors.torch import load_file

    # Exercise the actual paper ranks and 16-slot block on a small residual width.
    lift_path = tmp_path / "lift.pt"
    torch.save(
        {
            "features": [
                "emb",
                "k19",
                "v19",
                "k23",
                "v23",
                "conv20",
                "conv21",
                "conv22",
            ],
            "E": torch.randn(192, 256) / 192**0.5,
            "D": torch.randn(256, 512) / 16,
            "c": torch.randn(512),
            "mx": torch.zeros(192),
            "sx": torch.ones(192),
        },
        lift_path,
    )
    short, long = tmp_path / "short", tmp_path / "long"
    common = [
        "--model",
        str(verifier[0]),
        "--captures",
        str(captures),
        "--max-steps",
        "1",
        "--max-anchors",
        "2",
        "--device",
        "cpu",
    ]
    main(
        [
            *common,
            "--output",
            str(short),
            "--arm",
            LINEAR,
            "--lift-init",
            str(lift_path),
            "--mask-token-id",
            "63",
        ],
        default_arms=ARMS,
    )
    main([*common, "--output", str(long), "--init-draft", str(short)])
    first = load_file(short / "model.safetensors")
    second = load_file(long / "model.safetensors")
    assert "embed_tokens.weight" not in first and "verifier_lm_head.weight" not in first
    assert not torch.equal(first["top_lift_dec.weight"], second["top_lift_dec.weight"])
    key = "top.3.layer.self_attn.k_proj.weight"
    assert torch.equal(first[key], second[key])
    with pytest.raises(FileExistsError):
        main([*common, "--output", str(long), "--init-draft", str(short)])


def test_capture_order_and_optimizer(verifier, captures, tmp_path):
    from linear_spec.speculators_ext.train import optimizer_for, read_capture

    model = _model(verifier, LINEAR, tmp_path)
    optimizer = optimizer_for(model, 0.001)
    rates = {
        id(p): group["lr"] for group in optimizer.param_groups for p in group["params"]
    }
    assert rates[id(model.top[0].layer.mixer.in_proj_qkv.weight)] == 0.0001
    assert rates[id(model.top[-1].lag_o.weight)] == 0.001
    assert id(model.top[-1].layer.self_attn.k_proj.weight) not in rates
    model.config.aux_hidden_state_layer_ids.reverse()
    with pytest.raises(ValueError, match="capture_ids"):
        read_capture(captures / "hs_0.safetensors", model.config)
