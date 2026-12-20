# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Resolve one released training recipe against a local Qwen3.5 verifier."""

from __future__ import annotations

import json
from pathlib import Path

from ..target_model import checkpoint
from .config_builder import build_config
from .model import LinearSpecConfig

# These are alternate names, not copies of the recipes. DFlash shares a key
# across the two 32-layer targets; their widths come from the verifier.
ARM_ALIASES = {
    "linearspec-2b": "tc20_0l_ftk_lr1_lag_mkg_tconv_ptr_r3_ml256q2_nh",
    "linearspec-4b": "tc28_0l_ftk_lr1_lag_mkg_tconv_ptr_r3_ml256v3_nh",
    "linearspec-9b": "tc28_0l_ftk_lr1_lag_mkg_tconv_ptr_r3_ml256q9_nh",
    "dflash-2b": "dflash_zlab_q2",
    "dflash-4b": "dflash_zlab",
    "dflash-9b": "dflash_zlab",
    "dspark-2b": "dspark_zlab_q2",
    "dspark-4b": "dspark_zlab",
    "dspark-9b": "dspark_zlab_q9",
}


def config_for_arm(
    verifier: str,
    arms: Path,
    name: str,
    *,
    lift_init: Path | None = None,
    mask_token_id: int | None = None,
    device: str = "cuda",
) -> LinearSpecConfig:
    recipes = json.loads(arms.read_text(encoding="utf-8"))["arms"]
    for alias, key in ARM_ALIASES.items():
        if key in recipes:
            # An explicit key in a custom --arms file always takes precedence.
            recipes.setdefault(alias, recipes[key])
    if name not in recipes:
        raise ValueError(f"Unknown arm {name!r}; expected one of {', '.join(recipes)}")
    recipe = recipes[name]
    options = dict(recipe["options"])
    linear = bool(options.get("top_layers"))
    if linear != (lift_init is not None):
        raise ValueError("Pass --lift-init for fresh LinearSpec training only")
    if lift_init is not None:
        options["top_lift_init"] = str(lift_init.resolve(strict=True))
    depth = checkpoint.text_config(verifier)["num_hidden_layers"]
    last = recipe["capture_ids"][-1]
    if last != depth - (1 if linear else 2):
        raise ValueError(f"Arm {name!r} does not match a {depth}-layer verifier")
    return build_config(
        verifier,
        recipe["capture_ids"],
        recipe["gdn_layers"],
        recipe["state_layer_map"],
        recipe["num_layers"],
        mask_token_id=mask_token_id,
        draft_attn_impl="eager" if device == "cpu" else "simple_flex_attention",
        **options,
    )
