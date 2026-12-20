# Copyright (c) Meta Platforms, Inc. and affiliates.

"""The VLM wrapper, not just its decoder, determines whether the head is tied."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from linear_spec.runtime import checkpoints, prepare
from linear_spec.target_model import checkpoint


def test_vlm_tied_head_survives_draft_reload(verifier, tmp_path):
    pytest.importorskip("speculators")
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    from linear_spec.speculators_ext.arms import ARM_ALIASES
    from linear_spec.speculators_ext.config_builder import build_config
    from linear_spec.speculators_ext.model import LinearSpecDraftModel

    text = checkpoint.text_config(verifier[0])
    text["tie_word_embeddings"] = False
    config = Qwen3_5Config(
        text_config=text,
        tie_word_embeddings=True,
        vision_config={
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "out_hidden_size": 32,
            "num_position_embeddings": 64,
        },
    )
    target = tmp_path / "vlm"
    vlm = Qwen3_5ForConditionalGeneration(config)
    vlm.save_pretrained(target)
    assert "lm_head.weight" not in checkpoint.weight_map(str(target))
    assert not json.loads((target / "config.json").read_text())["text_config"][
        "tie_word_embeddings"
    ]
    arms = Path(__file__).resolve().parents[2] / "configs/e3/arms.json"
    recipe = json.loads(arms.read_text())["arms"][ARM_ALIASES["linearspec-2b"]]
    draft = LinearSpecDraftModel(
        build_config(
            str(target),
            recipe["capture_ids"],
            [],
            [],
            0,
            mask_token_id=63,
            draft_attn_impl="eager",
            **recipe["options"],
        )
    )
    draft.load_verifier_weights()
    draft.save_draft(tmp_path / "draft")
    restored = LinearSpecDraftModel.from_pretrained(
        tmp_path / "draft", verifier=str(target)
    )
    for model in (draft, restored):
        torch.testing.assert_close(model.verifier_lm_head.weight, vlm.lm_head.weight)


@pytest.mark.parametrize(
    "outer,inner,stored,tied",
    [
        (True, False, False, True),
        (False, True, False, False),
        (None, True, False, True),
        (None, None, False, False),
        (True, False, True, True),
        (False, True, True, False),
    ],
)
def test_serving_and_baseline_tying(tmp_path, outer, inner, stored, tied):
    text = {
        "hidden_size": 4,
        "vocab_size": 2,
        "rms_norm_eps": 1e-6,
        "num_hidden_layers": 24,
    }
    raw = {"text_config": text}
    if outer is not None:
        raw["tie_word_embeddings"] = outer
    if inner is not None:
        text["tie_word_embeddings"] = inner
    (tmp_path / "config.json").write_text(json.dumps(raw))
    emb = torch.ones(2, 4, dtype=torch.bfloat16)
    weights = {
        "model.language_model.embed_tokens.weight": emb,
        "model.language_model.norm.weight": torch.ones(4),
    }
    if stored:
        weights["lm_head.weight"] = -emb
    save_file(weights, tmp_path / "model.safetensors")
    target = prepare.read_config(tmp_path)
    baseline = prepare.dflash_config(
        {
            "block_size": 16,
            "mask_token_id": 1,
            "aux_hidden_state_layer_ids": [2, 5, 8, 11, 13, 16, 19, 22],
            "transformer_layer_config": {
                "hidden_size": 4,
                "vocab_size": 2,
                "num_hidden_layers": 6,
                "head_dim": 128,
            },
        },
        target,
    )
    assert baseline["tie_word_embeddings"] is tied
    model = torch.nn.Module()
    if not tied and not stored:
        with pytest.raises(ValueError, match="Untied verifier has no lm_head.weight"):
            checkpoints._verifier(model, str(tmp_path), SimpleNamespace(**target))
        return
    checkpoints._verifier(model, str(tmp_path), SimpleNamespace(**target))
    head = model.verifier_lm_head.weight
    assert (head is model.embed_tokens.weight) == (not stored)
    torch.testing.assert_close(head, -emb if stored else emb)
