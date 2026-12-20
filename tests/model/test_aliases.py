# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Short trainer names must resolve to the original, unmodified recipes."""

import json
from importlib.util import find_spec
from pathlib import Path

import pytest

if find_spec("speculators") is None:
    pytest.skip("Requires the training environment", allow_module_level=True)

from transformers import Qwen3_5TextConfig

from linear_spec.speculators_ext.arms import ARM_ALIASES, config_for_arm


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
    # Keep the tiny 24-layer quickstart valid alongside both released widths.
    depth, width = {"2b": (24, 32), "4b": (32, 2560), "9b": (32, 4096)}[
        alias.rsplit("-", 1)[1]
    ]
    Qwen3_5TextConfig(num_hidden_layers=depth, hidden_size=width).save_pretrained(
        tmp_path
    )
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


@pytest.mark.parametrize("method", ["linearspec", "dflash", "dspark"])
@pytest.mark.parametrize(
    "size,expected,wrong", [("4b", 2560, 4096), ("9b", 4096, 2560)]
)
def test_rejects_other_32_layer_width(tmp_path, method, size, expected, wrong):
    Qwen3_5TextConfig(num_hidden_layers=32, hidden_size=wrong).save_pretrained(tmp_path)
    lift = None
    if method == "linearspec":
        lift = tmp_path / "lift.pt"
        lift.touch()
    alias = f"{method}-{size}"
    names = [alias]
    if method != "dflash":  # The original DFlash key works with both widths.
        names.append(ARM_ALIASES[alias])
    for name in names:
        with pytest.raises(ValueError, match=f"hidden_size={expected}"):
            config_for_arm(str(tmp_path), ARMS, name, lift_init=lift, device="cpu")


def test_explicit_custom_alias_does_not_inherit_width(tmp_path):
    Qwen3_5TextConfig(num_hidden_layers=32, hidden_size=4096).save_pretrained(tmp_path)
    recipes = json.loads(ARMS.read_text(encoding="utf-8"))["arms"]
    recipes["dflash-4b"] = recipes["dspark_zlab_q9"]
    path = tmp_path / "custom.json"
    path.write_text(json.dumps({"arms": recipes}), encoding="utf-8")
    config = config_for_arm(
        str(tmp_path), path, "dflash-4b", mask_token_id=3, device="cpu"
    )
    assert config.markov_head == "vanilla"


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
