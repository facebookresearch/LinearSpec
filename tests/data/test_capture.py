# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Check the token, mask, layer and next-token alignment consumed by training."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from torch import nn

from linear_spec.data import capture


class Shift(nn.Module):
    def forward(self, hidden_states):
        return hidden_states.roll(1, dims=-1)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(8, 8, _weight=torch.eye(8))
        self.layers = nn.ModuleList([Shift(), Shift()])

    def forward(self, input_ids, *, use_cache, return_dict):
        assert use_cache is False and return_dict is True
        hidden = self.layers[0](self.embed_tokens(input_ids))
        return SimpleNamespace(last_hidden_state=self.layers[1](hidden_states=hidden))


def target():
    model = nn.Module()
    model.model = nn.Module()
    model.model.language_model = Decoder()
    model.lm_head = nn.Identity()
    return model.eval()


def test_training_file_contract(tmp_path, monkeypatch):
    monkeypatch.setattr(capture, "load_target", lambda directory, device: target())
    src, out = tmp_path / "rows", tmp_path / "captures"
    row = {"input_ids": [1, 4, 7, 3, 6], "loss_mask": [0, 0, 0, 1, 1]}
    src.write_text(json.dumps(row) + "\n", encoding="utf-8")
    capture.main(
        [
            "--model",
            str(tmp_path),
            "--input",
            str(src),
            "--output",
            str(out),
            "--ids",
            "1",
            "0",
            "--seq-length",
            "5",
            "--chunk-size",
            "2",
        ]
    )
    with safe_open(out / "hs_0.safetensors", framework="pt") as f:
        assert json.loads(f.metadata()["capture_ids"]) == [1, 0]
        assert set(f.keys()) == {
            "token_ids",
            "loss_mask",
            "aux_hidden_states",
            "target_ids",
        }
        for key, expected in (
            ("token_ids", row["input_ids"]),
            ("loss_mask", row["loss_mask"]),
            ("target_ids", [3, 6, 1, 5, 0]),
        ):
            tensor = f.get_tensor(key)
            assert tensor.dtype == torch.long
            assert tensor.tolist() == expected
        aux = f.get_tensor("aux_hidden_states")
        assert aux.shape == (5, 2, 8)
        assert aux.dtype == torch.bfloat16
        assert aux[:, 0].argmax(-1).tolist() == [2, 5, 0, 4, 7]
        assert aux[:, 1].argmax(-1).tolist() == row["input_ids"]


@pytest.mark.parametrize(
    ("overrides", "ids", "error"),
    [
        ({"input_ids": [1, 8]}, [1], "vocabulary"),
        ({"loss_mask": [0, 0]}, [0], "no_generated_tokens"),
        ({"metadata": {"finish_reason": "length"}}, [0], "truncated"),
        ({"metadata": {"finish_reason": "abort"}}, [0], "incomplete"),
        ({"input_ids": [1, 2, 3], "loss_mask": [0, 1, 1]}, [0], "too_long"),
        ({}, [2], "layer IDs"),
        ({}, [-1], "layer IDs"),
        ({}, [0, 0], "layer IDs"),
    ],
)
def test_bad_document_or_configuration(overrides, ids, error):
    row = {"input_ids": [1, 2], "loss_mask": [0, 1], **overrides}
    with pytest.raises(ValueError, match=error):
        capture.capture_document(target(), row, ids, seq_length=2)


def test_cpu_kernel_selection_is_scoped(monkeypatch):
    for name in ("fla", "causal_conv1d"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    with pytest.raises(ValueError, match="model import"):
        with capture._torch_only():
            assert sys.modules["fla"] is None
            assert sys.modules["causal_conv1d"] is None
            raise ValueError("model import failed")
    assert "fla" not in sys.modules and "causal_conv1d" not in sys.modules


@pytest.mark.parametrize("extension", ["fla", "causal_conv1d"])
def test_preloaded_extension_keeps_command_and_device(monkeypatch, extension):
    for name in ("fla", "causal_conv1d"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    loaded = SimpleNamespace()
    monkeypatch.setitem(sys.modules, extension, loaded)
    with pytest.raises(RuntimeError, match="fresh process") as error:
        with capture._torch_only():
            pytest.fail("must not replace a loaded extension")
    assert sys.modules[extension] is loaded
    message = str(error.value)
    assert extension in message
    # Reference decoding shares this guard on both CPU and CUDA.
    assert "linear_spec.data.capture" not in message
    assert "--device" not in message


def test_decoder_hooks_removed_on_failure():
    model = target()
    decoder = model.model.language_model

    def fail(*args, **kwargs):
        raise RuntimeError("synthetic decoder error")

    decoder.forward = fail
    with pytest.raises(RuntimeError, match="synthetic decoder error"):
        capture.capture_document(model, {"input_ids": [1, 2], "loss_mask": [0, 1]}, [0])
    assert not decoder.layers[0]._forward_pre_hooks
