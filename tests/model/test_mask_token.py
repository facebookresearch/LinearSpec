# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Text training must not need Qwen3.5 image or video preprocessing files."""

import pytest

from linear_spec.speculators_ext.mask_token import resolve_mask_token_id


def test_explicit_mask_without_tokenizer(tmp_path):
    assert resolve_mask_token_id(tmp_path, 64, 0) == 0
    for bad_id in (-1, 64):
        with pytest.raises(ValueError, match="outside"):
            resolve_mask_token_id(tmp_path, 64, bad_id)


def _tokenizer(path, count, **special):
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(WordLevel({str(i): i for i in range(count)}))
    PreTrainedTokenizerFast(tokenizer_object=backend, **special).save_pretrained(path)


def test_one_token_placeholder_is_not_a_vocabulary(tmp_path):
    _tokenizer(tmp_path, 1, pad_token="0")
    with pytest.raises(ValueError, match="local text tokenizer"):
        resolve_mask_token_id(tmp_path, 512)


def test_local_vlm_without_processor(tmp_path, monkeypatch):
    pytest.importorskip("speculators")
    from transformers import AutoProcessor, Qwen3_5Config, Qwen3_5TextConfig

    from linear_spec.speculators_ext.config_builder import build_config

    text = Qwen3_5TextConfig(num_hidden_layers=24, vocab_size=64)
    Qwen3_5Config(text_config=text.to_dict()).save_pretrained(tmp_path)
    _tokenizer(tmp_path, 63, pad_token="0")
    assert not (tmp_path / "preprocessor_config.json").exists()
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}

    def unexpected_processor(*args, **kwargs):
        pytest.fail("A text-only run must not load a vision processor")

    monkeypatch.setattr(AutoProcessor, "from_pretrained", unexpected_processor)
    cfg = build_config(str(tmp_path), [19, 20, 21, 22, 23], [], [], 0)
    assert cfg.mask_token_id == 63
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_mask_and_full_vocabulary_fallbacks(tmp_path):
    _tokenizer(tmp_path, 64, mask_token="17", pad_token="0")
    assert resolve_mask_token_id(tmp_path, 64) == 17
    with pytest.raises(ValueError, match="outside"):
        resolve_mask_token_id(tmp_path, 16)
    _tokenizer(tmp_path, 64, pad_token="0", eos_token="1")
    with pytest.warns(UserWarning, match="pad ID 0"):
        assert resolve_mask_token_id(tmp_path, 64) == 0
    _tokenizer(tmp_path, 64)
    with pytest.raises(ValueError, match="--mask-token-id"):
        resolve_mask_token_id(tmp_path, 64)
