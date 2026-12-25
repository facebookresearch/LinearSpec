# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Run the short local training command and check its split and output boundaries."""

from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def cli(
    root: Path, *extra: str, success: bool = True, use_tokenizer: bool = False
) -> str:
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        OMP_NUM_THREADS="1",
    )
    result = subprocess.run(
        [
            sys.executable,
            ROOT / "examples/train_local.py",
            "--model",
            "verifier",
            "--arm",
            "linearspec-2b",
            "--train",
            "train.jsonl",
            "--eval",
            "eval.jsonl",
            "--work-dir",
            "new run",
            "--device",
            "cpu",
            *([] if use_tokenizer else ["--mask-token-id", "511"]),
            *extra,
        ],
        cwd=root,
        env=env,
        text=True,
        capture_output=True,
        timeout=240,
    )
    assert result.returncode == (0 if success else 2), result.stdout + result.stderr
    return result.stdout if success else result.stderr


def test_local_training(tmp_path):
    pytest.importorskip("speculators")
    import torch
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    # Reuse the example's tiny verifier and disjoint synthetic documents.
    quickstart = runpy.run_path(str(ROOT / "examples/quickstart.py"))
    with torch.random.fork_rng(devices=[]):
        quickstart["make_inputs"](tmp_path)
    tokenizer = Tokenizer(WordLevel({str(i): i for i in range(512)}, unk_token="0"))
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="0", mask_token="511"
    ).save_pretrained(tmp_path / "verifier")
    stdout = cli(
        tmp_path,
        "--max-steps",
        "1",
        "--eval-anchors",
        "17",
        "--prompt",
        "3 4 5 6",
        "--max-new",
        "3",
        use_tokenizer=True,
    )
    assert '"steps": 1, "skipped_documents": 0' in stdout
    assert '"output_ids"' in stdout
    work = tmp_path / "new run"
    report = json.loads((work / "report.json").read_text())
    assert report["capture_ids"] == [19, 20, 21, 22, 23]
    assert report["options"]["mask_token_id"] == 511
    assert json.loads((work / "short/config.json").read_text())["mask_token_id"] == 511
    assert report["splits"]["train"]["documents"] == 4
    assert report["splits"]["eval"] == {"documents": 1, "anchors": 104}
    assert report["anchors"]["anchors"] == 104
    assert 1 <= report["greedy"]["al"] <= 16
    assert "prompt" not in report["options"]
    assert list(report["stages"]) == [
        "capture_train",
        "fit",
        "train",
        "capture_eval",
        "evaluate",
        "generate",
    ]
    for stage in report["stages"].values():
        assert stage["elapsed_seconds"] > 0
        assert stage["peak_cuda_allocated_bytes"] is None
    for split, folder in (("train", "captures"), ("eval", "eval-captures")):
        rows = (tmp_path / f"{split}.jsonl").read_text().splitlines()
        files = sorted((work / folder).glob("*.safetensors"))
        for path, row in zip(files, rows, strict=True):
            assert load_file(path)["token_ids"].tolist() == json.loads(row)["input_ids"]
    lift = torch.load(work / "lift.pt", map_location="cpu", weights_only=True)
    draft = load_file(work / "short/model.safetensors")
    encoder = draft["top_lift_enc.weight"]
    assert lift["rank"] == 256 and torch.isfinite(encoder).all()
    assert not torch.equal(encoder, lift["E"].T.float())
    records = (work / "anchors.jsonl").read_text().splitlines()
    assert [json.loads(row)["anchor"] for row in records] == list(range(8, 112))
    assert "already exists" in cli(tmp_path, success=False)
    assert json.loads((work / "report.json").read_text()) == report


@pytest.mark.parametrize(
    "arm,width", [("linearspec-4b", 4096), ("linearspec-9b", 2560)]
)
def test_wrong_32_layer_target_stops_before_capture(tmp_path, arm, width):
    model = tmp_path / "verifier"
    model.mkdir()
    text = {"model_type": "qwen3_5_text", "num_hidden_layers": 32, "hidden_size": width}
    (model / "config.json").write_text(json.dumps({"text_config": text}))
    for split in ("train", "eval"):
        (tmp_path / f"{split}.jsonl").touch()
    error = cli(tmp_path, "--arm", arm, success=False)
    assert arm in error and str(width) in error
    assert not (tmp_path / "new run").exists()


@pytest.mark.parametrize("case", ["broken", "config_only", "prompt_without_vocab"])
def test_broken_tokenizer_fails_before_capture(tmp_path, case):
    pytest.importorskip("transformers")
    model = tmp_path / "verifier"
    model.mkdir()
    text = {"model_type": "qwen3_5_text", "num_hidden_layers": 24, "vocab_size": 512}
    config = {"model_type": "qwen3_5", "text_config": text}
    (model / "config.json").write_text(json.dumps(config))
    (model / "model.safetensors").touch()
    if case == "broken":
        (model / "tokenizer.json").write_text("not a tokenizer")
    elif case == "prompt_without_vocab":
        (model / "tokenizer_config.json").write_text("{}")
    for split in ("train", "eval"):
        (tmp_path / f"{split}.jsonl").touch()
    if case == "prompt_without_vocab":
        error = cli(tmp_path, "--prompt", "hello", success=False)
    else:
        error = cli(tmp_path, use_tokenizer=True, success=False)
    assert "local text tokenizer" in error and "--mask-token-id" in error
    assert not (tmp_path / "new run").exists()


@pytest.mark.parametrize(
    "case,reason",
    [
        ("same file", "different files"),
        ("same prompt", "overlap"),
        ("same tokens", "overlap"),
        ("shared id", "overlap"),
        ("short fit", "257 training anchors"),
        ("short eval", "17 completion tokens"),
        ("bad mask", "binary"),
        ("bad token", "vocabulary"),
        ("empty eval", "No documents"),
        ("wrong target", "24-layer"),
        ("dangling symlink", "already exists"),
    ],
)
def test_reject_before_capture(tmp_path, case, reason):
    model = tmp_path / "verifier"
    model.mkdir()
    config = {
        "model_type": "qwen3_5_text",
        "num_hidden_layers": 32 if case == "wrong target" else 24,
        "vocab_size": 512,
    }
    (model / "config.json").write_text(json.dumps(config))
    (model / "model.safetensors").touch()  # Never opened for preflight failures.

    def row(i):
        return {"id": i, "input_ids": [i] * 161, "loss_mask": [0] + [1] * 160}

    train = tmp_path / "train.jsonl"
    held_out = tmp_path / "eval.jsonl"
    train.write_text(json.dumps(row(1)) + "\n" + json.dumps(row(2)))
    example = row(3)
    if case == "same prompt":
        example["input_ids"][0] = 1
    elif case == "same tokens":
        example["input_ids"] = row(1)["input_ids"]
        example["loss_mask"][1] = 0
    elif case == "shared id":
        example["primary_id"] = 2
    elif case == "short fit":
        train.write_text(json.dumps(row(1)))
    elif case == "short eval":
        example["loss_mask"] = [0] * 145 + [1] * 16
    elif case == "bad mask":
        example["loss_mask"][-1] = 2
    elif case == "bad token":
        example["input_ids"][-1] = 512
    elif case == "dangling symlink":
        (tmp_path / "new run").symlink_to(tmp_path / "absent")
    if case == "same file":
        held_out.hardlink_to(train)
    else:
        held_out.write_text("" if case == "empty eval" else json.dumps(example))
    assert reason in cli(tmp_path, success=False)
    assert not (tmp_path / "new run").exists()
