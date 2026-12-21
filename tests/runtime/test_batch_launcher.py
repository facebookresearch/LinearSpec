# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Check the opt-in serving contract without initializing a CUDA device."""

import json
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file

from linear_spec.runtime import serve


@pytest.fixture
def plan(tmp_path):
    target, draft = tmp_path / "target", tmp_path / "draft"
    rank = tmp_path / "rank.safetensors"
    target.mkdir()
    draft.mkdir()
    text = {
        "model_type": "qwen3_5_text",
        "num_hidden_layers": 32,
        "vocab_size": 248320,
        "hidden_size": 2560,
        "intermediate_size": 9216,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "rope_parameters": {"rope_type": "default", "partial_rotary_factor": 0.25},
    }
    cfg = {
        "top_layers": [28, 29, 30, 31],
        "markov_pointer": True,
        "transformer_layer_config": {"hidden_size": 2560},
    }
    for folder, config in ((target, {"text_config": text}), (draft, cfg)):
        (folder / "config.json").write_text(json.dumps(config))
        save_file({"unused": torch.ones(1)}, folder / "model.safetensors")
    save_file({"token_rank": torch.arange(65536)}, rank)
    args = serve.parser().parse_args(
        [
            "--method",
            "linearspec",
            "--target",
            str(target),
            "--draft",
            str(draft),
            "--token-rank",
            str(rank),
            "--max-running-requests",
            "3",
            "--dry-run",
        ]
    )
    return args, text


def test_opt_in_and_rounded_capacity(plan, monkeypatch):
    args, _ = plan
    monkeypatch.setenv("LINEAR_SPEC_BATCHED", "1")
    with patch.object(torch.cuda, "is_available", side_effect=AssertionError):
        _, env = serve.server_config(args)
        assert env["LINEAR_SPEC_BATCHED"] == "0"
        assert env["LINEAR_SPEC_HEAD_BACKEND"] == "auto"
        args.batched = True
        argv, env = serve.server_config(args)
        assert env["LINEAR_SPEC_BATCHED"] == "1"
        assert env["LINEAR_SPEC_BATCH_MAX"] == "4"
        assert env["LINEAR_SPEC_HEAD_BACKEND"] == "persistent"
        assert argv[argv.index("--max-running-requests") + 1] == "3"
        assert "--batched" not in argv


@pytest.mark.parametrize("method", ["linearspec", "dflash", "dspark"])
def test_graph_capacity_covers_scheduler(plan, method):
    args, text = plan
    args.method = method
    args.batched = True
    for limit in range(2, 33):
        args.max_running_requests = limit
        cap = serve._batch_capacity(args, text)
        assert cap in (2, 4, 8, 16, 32) and cap // 2 < limit <= cap


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("method", "plain", "requires linearspec"),
        ("method", "stock-dflash", "requires linearspec"),
        ("max_running_requests", 1, "between 2 and 32"),
        ("max_running_requests", 33, "between 2 and 32"),
        ("head_backend", "torch", "persistent"),
        ("context_length", 141313, "141312"),
    ],
)
def test_invalid_combinations(plan, field, value, reason):
    args, _ = plan
    args.batched = True
    setattr(args, field, value)
    with pytest.raises(ValueError, match=reason):
        serve.server_config(args)


@pytest.mark.parametrize(
    "key,value",
    [
        ("hidden_size", 4096),
        ("hidden_size", 2048),
        ("head_dim", 128),
        ("linear_num_value_heads", 16),
        ("rope_parameters", {}),
    ],
)
def test_fails_closed_on_unsupported_shapes(plan, key, value):
    args, text = plan
    args.batched = True
    text[key] = value
    with pytest.raises(ValueError, match="--batched"):
        serve._batch_capacity(args, text)


def test_batched_image_inputs_use_mrope_only_in_inherited_worker(plan):
    args, _ = plan
    args.batched = args.multimodal = True
    _, env = serve.server_config(args)
    assert env["LINEAR_SPEC_MULTIMODAL"] == env["LINEAR_SPEC_MROPE"] == "1"
    assert env["LINEAR_SPEC_BATCHED"] == "1"


def test_live_batch_checks_hopper_opt_in_and_never_falls_back(plan, monkeypatch):
    from types import SimpleNamespace

    args, _ = plan
    args.batched = True
    args.dry_run = False
    props = SimpleNamespace(
        major=9,
        minor=0,
        multi_processor_count=132,
        name="NVIDIA H100",
        total_memory=int(95.1 * 2**30),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    monkeypatch.delenv("LINEAR_SPEC_EXPERIMENTAL_SM90", raising=False)
    with pytest.raises(ValueError, match="LINEAR_SPEC_EXPERIMENTAL_SM90"):
        serve.server_config(args, resolve_device=True)
    monkeypatch.setenv("LINEAR_SPEC_EXPERIMENTAL_SM90", "1")
    _, env = serve.server_config(args, resolve_device=True)
    assert env["LINEAR_SPEC_HEAD_BACKEND"] == "persistent"
    args.head_backend = "torch"
    with pytest.raises(ValueError, match="persistent"):
        serve.server_config(args, resolve_device=True)


def test_reject_unsupported_baseline_projection(plan):
    args, text = plan
    args.method = "dflash"
    args.batched = True
    args.token_rank = None
    cfg = {
        **text,
        "dflash_config": {"block_size": 16},
        "head_dim": 128,
        "num_hidden_layers": 6,
        "num_key_value_heads": 8,
        "num_attention_heads": 32,
        "intermediate_size": 9344,
    }
    (args.draft / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="six-layer"):
        serve.server_config(args)
    cfg["intermediate_size"] = 9216
    (args.draft / "config.json").write_text(json.dumps(cfg))
    assert serve.server_config(args)[1]["LINEAR_SPEC_BATCHED"] == "1"


def test_decode_rows_checked_before_gather():
    from linear_spec.runtime.sglang_gdn import SGLangGDNDrafter

    drafter = SGLangGDNDrafter.__new__(SGLangGDNDrafter)
    drafter.batch_max = 4
    drafter.r2t_w = 128
    drafter.max_context = 120
    drafter.tok_hist = torch.zeros(5, 160, dtype=torch.int32)
    rows = torch.tensor([1, 4])
    lengths = torch.tensor([1, 112], dtype=torch.int32)
    drafter.check_decode_rows(rows, lengths)
    with pytest.raises(ValueError, match="request row"):
        drafter.check_decode_rows(rows[:1], lengths)
    for r, t in ((-1, 10), (5, 10), (1, 0), (1, 113)):
        with pytest.raises(RuntimeError, match="Invalid batched decode"):
            drafter.check_decode_rows(torch.tensor([r]), torch.tensor([t]))
