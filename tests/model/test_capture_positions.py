# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Image coordinates must never become physical indices into the training data."""

import json
from importlib.util import find_spec
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from linear_spec.eval.evaluate import fixed_anchors
from linear_spec.eval.evaluate import read_capture as eval_capture

if find_spec("speculators") is None:
    pytest.skip("Requires the training environment", allow_module_level=True)

from linear_spec.speculators_ext.config_builder import build_config
from linear_spec.speculators_ext.model import LinearSpecDraftModel
from linear_spec.speculators_ext.train import read_capture as train_capture


LAYERS = [19, 20, 21, 22, 23]


def _capture(folder, **changes):
    tensors = load_file(folder / "hs_0.safetensors")
    t = tensors["token_ids"].numel()
    tensors["loss_mask"][:12] = 0
    pos = torch.arange(t).repeat(3, 1)
    # A 2x2 image after two prefix tokens occupies two rotary positions.
    pos[:, 2:6] = torch.tensor([[2, 2, 2, 2], [2, 2, 3, 3], [2, 3, 2, 3]])
    pos[:, 6:] -= 2
    tensors.update(mrope_positions=pos, mrope_position_delta=torch.tensor([-2]))
    tensors.update(changes)
    path = folder / "image.safetensors"
    save_file(tensors, path, metadata={"capture_ids": json.dumps(LAYERS)})
    return path, pos


def test_metadata_alone_prevents_text_fallback(captures):
    path = captures / "broken.safetensors"
    save_file(
        load_file(captures / "hs_0.safetensors"),
        path,
        metadata={"capture_ids": json.dumps(LAYERS), "modality": "image"},
    )
    config = SimpleNamespace(aux_hidden_state_layer_ids=LAYERS)
    with pytest.raises(ValueError, match="must include mrope_positions"):
        train_capture(path, config)
    with pytest.raises(ValueError, match="must include mrope_positions"):
        eval_capture(path, LAYERS)


def test_readers_keep_image_coordinates(captures):
    file, pos = _capture(captures)
    config = SimpleNamespace(
        aux_hidden_state_layer_ids=LAYERS,
        transformer_layer_config=SimpleNamespace(hidden_size=32),
        draft_vocab_size=64,
    )
    for record in (train_capture(file, config), eval_capture(file, LAYERS)):
        torch.testing.assert_close(record["position_ids"], pos[None])
    plain = captures / "hs_0.safetensors"
    assert "position_ids" not in train_capture(plain, config)
    assert "position_ids" not in eval_capture(plain, LAYERS)


@pytest.mark.parametrize(
    "changes",
    [
        {"mrope_position_delta": torch.tensor([0])},
        {"mrope_positions": torch.zeros(3, 40, dtype=torch.long)},
        {"mrope_positions": torch.arange(40).float().repeat(3, 1)},
        {"mrope_positions": torch.arange(40).long()},
    ],
)
def test_inconsistent_mrope_is_not_treated_as_text(captures, changes):
    path, _ = _capture(captures, **changes)
    with pytest.raises(ValueError, match="positions|axes|delta"):
        eval_capture(path, LAYERS)


def test_rotary_offset_changes_coordinates_not_label_indices(captures, verifier):
    path, pos = _capture(captures)
    batch = eval_capture(path, LAYERS)
    config = build_config(
        str(verifier[0]),
        LAYERS,
        [],
        [],
        0,
        mask_token_id=63,
        draft_attn_impl="eager",
        top_layers=[20, 21, 22, 23],
        top_lift_rank=8,
        top_lift_kv=[19, 23],
        top_lift_conv=[20, 21, 22],
        markov_head="gdn",
        markov_pointer=True,
        markov_state_layer=22,
        markov_pointer_layer=23,
        markov_rank=8,
        top_feature_at=[20],
        top_feature_loss=0.1,
    )
    model = LinearSpecDraftModel(config)
    model.load_verifier_weights()
    model.eval()
    anchors = torch.tensor([13, 16])
    observed = []
    with (
        torch.no_grad(),
        fixed_anchors(anchors),
        model.top[-1].register_forward_pre_hook(lambda _, args: observed.append(args)),
    ):
        _, _, labels, _, indices = model._backbone_forward(**batch, max_anchors=2)
    assert len(observed) == 1
    torch.testing.assert_close(observed[0][-2], pos)
    rows = anchors[:, None] + torch.arange(16)
    torch.testing.assert_close(observed[0][-1], rows - 2)
    torch.testing.assert_close(indices.view(2, 16), rows)
    torch.testing.assert_close(
        labels.view(2, 16)[:, 1:], batch["target_ids"][0, rows[:, :-1]]
    )
