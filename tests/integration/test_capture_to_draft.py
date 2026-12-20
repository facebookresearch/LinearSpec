# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Test the boundaries between the data, calibration and training packages."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
ARM = "tc20_0l_ftk_lr1_lag_mkg_tconv_ptr_r3_ml256q2_nh"


def _cli(*args: str | Path) -> None:
    env = dict(
        os.environ, HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1"
    )
    subprocess.run([sys.executable, *args], env=env, cwd=ROOT, check=True, timeout=120)


def _make_target(directory: Path) -> None:
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    # Preserve the real 2B layer indices, projection rank and block size, but
    # shrink the vocabulary and attention, GDN and feed-forward widths.
    config = Qwen3_5TextConfig(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=24,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        tie_word_embeddings=True,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [2, 3, 3],
        },
    )
    Qwen3_5ForCausalLM(config).eval().save_pretrained(directory)


def test_capture_fit_train_reload(tmp_path):
    pytest.importorskip("speculators")
    from linear_spec.speculators_ext.config_builder import build_config
    from linear_spec.speculators_ext.model import LinearSpecDraftModel

    torch.manual_seed(7)
    model = tmp_path / "verifier"
    _make_target(model)
    rows, captures, lift = (
        tmp_path / "rows.jsonl",
        tmp_path / "captures",
        tmp_path / "lift.pt",
    )
    with rows.open("w", encoding="utf-8") as f:
        for _ in range(5):
            sample = {
                "input_ids": torch.randint(4, 500, (140,)).tolist(),
                "loss_mask": [0] * 8 + [1] * 132,
            }
            f.write(json.dumps(sample) + "\n")
    arm = json.loads((ROOT / "configs/e3/arms.json").read_text())["arms"][ARM]
    layers = arm["capture_ids"]
    _cli(
        "-m",
        "linear_spec.data.capture",
        "--model",
        model,
        "--input",
        rows,
        "--output",
        captures,
        "--ids",
        *map(str, layers),
        "--device",
        "cpu",
    )
    _cli(
        "scripts/fit_lift.py",
        "--model",
        model,
        "--captures",
        captures,
        "--output",
        lift,
        "--device",
        "cpu",
    )
    cfg = build_config(
        str(model),
        layers,
        [],
        [],
        0,
        mask_token_id=511,
        draft_attn_impl="eager",
        **(arm["options"] | {"top_lift_init": str(lift)}),
    )
    draft = LinearSpecDraftModel(cfg)
    draft.load_verifier_weights()
    draft.train()
    record = load_file(captures / "hs_0.safetensors")
    tokens = record["token_ids"][None]
    _, loss, metrics = draft(
        hidden_states=record["aux_hidden_states"].float().flatten(1)[None],
        input_ids=tokens,
        loss_mask=record["loss_mask"][None],
        document_ids=torch.zeros_like(tokens),
        target_ids=record["target_ids"][None],
        max_anchors=5,
        ce_rows=16,
    )
    assert torch.isfinite(loss)
    assert metrics["full_acc_total"] == 5 * 15
    loss.backward()
    grad = draft.top_lift_enc.weight.grad
    assert torch.isfinite(grad).all() and grad.norm() > 0
    torch.optim.AdamW(draft.parameters()).step()
    draft.save_draft(tmp_path / "draft")
    lift.unlink()  # Loading a trained checkpoint must not depend on calibration.
    restored = LinearSpecDraftModel.from_pretrained(
        tmp_path / "draft", verifier=str(model)
    )
    torch.testing.assert_close(restored.top_lift_enc.weight, draft.top_lift_enc.weight)
    assert restored.config.top_lift_init is None

    # A different synthetic document exercises dense evaluation. Use a chunk
    # size that does not divide the anchor count; no final rows should be lost.
    from linear_spec.eval.evaluate import evaluate_dense, read_capture

    batch = read_capture(captures / "hs_1.safetensors", layers)
    records = list(evaluate_dense(restored, batch, 17, 64, "example"))
    assert [r["anchor"] for r in records] == list(range(8, 140 - 16))
    assert all(1 <= r["tau"] <= 16 for r in records)
