# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Short trainer names must resolve to the original, unmodified recipes."""

import json
from importlib.util import find_spec
from pathlib import Path

import pytest

if find_spec("speculators") is None:
    pytest.skip("Requires the training environment", allow_module_level=True)

from transformers import Qwen3_5TextConfig

from linear_spec.speculators_ext.arms import config_for_arm


ARMS = Path(__file__).resolve().parents[2] / "configs/e3/arms.json"


@pytest.mark.parametrize(
    "alias,key",
    [
        ("linearspec-2b", "tc20_0l_ftk_lr1_lag_mkg_tconv_ptr_r3_ml256q2_nh"),
        ("linearspec-4b", "tc28_0l_ftk_lr1_lag_mkg_tconv_ptr_r3_ml256v3_nh"),
        ("linearspec-9b", "tc28_0l_ftk_lr1_lag_mkg_tconv_ptr_r3_ml256q9_nh"),
        ("dflash-2b", "dflash_zlab_q2"),
        ("dflash-4b", "dflash_zlab"),
        ("dflash-9b", "dflash_zlab"),
        ("dspark-2b", "dspark_zlab_q2"),
        ("dspark-4b", "dspark_zlab"),
        ("dspark-9b", "dspark_zlab_q9"),
    ],
)
def test_alias_matches_original(tmp_path, alias, key):
    depth = 24 if alias.endswith("-2b") else 32
    Qwen3_5TextConfig(num_hidden_layers=depth).save_pretrained(tmp_path)
    lift = None
    if alias.startswith("linearspec-"):
        lift = tmp_path / "lift.pt"
        lift.touch()  # Only building the config, not loading model weights.

    def build(path, name):
        return config_for_arm(
            str(tmp_path), path, name, lift_init=lift, mask_token_id=3, device="cpu"
        ).model_dump()

    original = build(ARMS, key)
    assert build(ARMS, alias) == original
    # Some 4B and 9B configs are identical. Isolate the key to catch swaps.
    recipe = json.loads(ARMS.read_text(encoding="utf-8"))["arms"][key]
    subset = tmp_path / "subset.json"
    subset.write_text(json.dumps({"arms": {key: recipe}}), encoding="utf-8")
    assert build(subset, alias) == original


def test_custom_keys_take_precedence(tmp_path):
    Qwen3_5TextConfig(num_hidden_layers=24).save_pretrained(tmp_path)
    recipes = json.loads(ARMS.read_text(encoding="utf-8"))["arms"]
    custom = {
        "dflash_zlab_q2": recipes["dflash_zlab_q2"],
        "dflash-2b": recipes["dspark_zlab_q2"],
    }
    path = tmp_path / "custom.json"
    path.write_text(json.dumps({"arms": custom}), encoding="utf-8")
    config = config_for_arm(str(tmp_path), path, "dflash-2b", mask_token_id=3)
    assert config.markov_head == "vanilla"
    with pytest.raises(ValueError, match="Unknown arm 'dspark-2b'"):
        config_for_arm(str(tmp_path), path, "dspark-2b", mask_token_id=3)


def test_alias_keeps_lift_and_depth_checks(tmp_path):
    Qwen3_5TextConfig(num_hidden_layers=24).save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="--lift-init"):
        config_for_arm(str(tmp_path), ARMS, "linearspec-2b")
    with pytest.raises(ValueError, match="--lift-init"):
        config_for_arm(str(tmp_path), ARMS, "dflash-2b", lift_init=tmp_path / "lift.pt")
    with pytest.raises(ValueError, match="24-layer verifier"):
        config_for_arm(str(tmp_path), ARMS, "dspark-9b")
