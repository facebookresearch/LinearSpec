# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Local images, prompt-only requests and a random, CPU-only Qwen3.5 VLM."""

from __future__ import annotations

import base64
import inspect
import json
import os
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from linear_spec.data import multimodal as mm
from linear_spec.eval.benchmark import request_body
from linear_spec.eval.evaluate import anchor_positions, read_capture

ROOT = Path(__file__).resolve().parents[2]


def cli(*args, check=True):
    env = dict(
        os.environ, HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1"
    )
    return subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        env=env,
        check=check,
        timeout=120,
        text=True,
        capture_output=True,
    )


@pytest.fixture
def images(tmp_path):
    image = pytest.importorskip("PIL.Image")
    paths = [tmp_path / "red.png", tmp_path / "blue.jpg"]
    image.new("RGB", (24, 16), "red").save(paths[0])
    image.new("RGB", (16, 32), "blue").save(paths[1])
    return paths


def test_local_request_preserves_image_order(tmp_path, images):
    output = tmp_path / "prompts.jsonl"
    cli(
        "examples/multimodal.py",
        "--image",
        images[1],
        "--image",
        images[0],
        "--prompt",
        "Compare A and B.",
        "--output",
        output,
    )
    row = json.loads(output.read_text())
    assert set(row) == {"id", "text", "image_data"}
    body = request_body(row, limit=10)
    marker = "<|vision_start|><|image_pad|><|vision_end|>"
    assert body["text"] == (
        f"<|im_start|>user\n{marker}{marker}Compare A and B.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    for url, kind, path in zip(
        body["image_data"], ("jpeg", "png"), reversed(images), strict=True
    ):
        header, payload = url.split(",")
        assert header == f"data:image/{kind};base64"
        assert base64.b64decode(payload, validate=True) == path.read_bytes()


def test_manifest_paths_and_atomic_output(tmp_path, images):
    manifest, output = tmp_path / "input", tmp_path / "output"
    row = {"id": "demo", "prompt": "Read", "images": [images[0].name]}
    args = ("examples/multimodal.py", "--input", manifest, "--output", output)
    for bad in (row, {**row, "id": "next", "response": "Not a prompt"}):
        manifest.write_text(json.dumps(row) + "\n" + json.dumps(bad))
        assert cli(*args, check=False).returncode != 0
        assert not output.exists()
    manifest.write_text(json.dumps(row))
    cli(*args)
    assert json.loads(output.read_text())["id"] == "demo"
    with pytest.raises(FileExistsError):
        mm.write_prompts(output, [])


def test_reject_nonlocal_or_malformed_media(tmp_path):
    for paths in ([], "a.jpg", ["https://example.invalid/a.png"], ["missing.png"]):
        with pytest.raises(ValueError):
            mm.image_files({"images": paths}, tmp_path)
    with pytest.raises(ValueError, match="control tokens"):
        mm.benchmark_row("demo", "<|image_pad|>")
    pytest.importorskip("PIL")
    with pytest.raises(ValueError, match="decodable"):
        mm.benchmark_row("demo", "Read", [b"\x89PNG\r\n\x1a\nnot a picture"])


@pytest.mark.parametrize("kind", ["document", "chart", "text"])
def test_repeatable_synthetic_requests(tmp_path, kind):
    if kind != "text":
        image = pytest.importorskip("PIL.Image")
    size = ("--records", "500") if kind == "text" else ("--pages", "2")
    files = [tmp_path / name for name in ("first", "second")]
    for path in files:
        cli(
            "examples/synthetic_benchmark.py",
            "--kind",
            kind,
            "--count",
            "2",
            "--seed",
            "4",
            *size,
            "--output",
            path,
        )
    assert files[0].read_bytes() == files[1].read_bytes()
    rows = [json.loads(line) for line in files[0].read_text().splitlines()]
    assert len(rows) == len({row["id"] for row in rows}) == 2
    for row in rows:
        body = request_body(row, limit=20)
        if kind == "text":
            assert "image_data" not in body
            assert body["text"].count(" units\n") == 500
        else:
            a, b = body["image_data"]
            assert a != b
            with image.open(BytesIO(base64.b64decode(a.split(",")[1]))) as page:
                assert page.format == "PNG"
                assert page.getextrema()[0][0] < page.getextrema()[0][1]


@pytest.fixture(scope="module")
def tiny_target(tmp_path_factory):
    pytest.importorskip("transformers", minversion="5.12.1")
    pytest.importorskip("torchvision")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        PreTrainedTokenizerFast,
        Qwen2VLImageProcessor,
        Qwen3_5Config,
        Qwen3_5ForConditionalGeneration,
        Qwen3VLProcessor,
        Qwen3VLVideoProcessor,
    )

    vocab = [
        "[UNK]",
        "<|im_start|>",
        "<|im_end|>",
        "<|vision_start|>",
        "<|image_pad|>",
        "<|vision_end|>",
        "<|video_pad|>",
        "user",
        "assistant",
        "Read",
        "chart",
        "red",
        "blue",
        "<think>",
        "</think>",
    ]
    raw = Tokenizer(
        models.WordLevel({t: i for i, t in enumerate(vocab)}, unk_token="[UNK]")
    )
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    processor = Qwen3VLProcessor(
        tokenizer=PreTrainedTokenizerFast(
            tokenizer_object=raw, unk_token="[UNK]", extra_special_tokens=vocab[1:7]
        ),
        image_processor=Qwen2VLImageProcessor(
            patch_size=4,
            temporal_patch_size=2,
            merge_size=2,
            size={"shortest_edge": 256, "longest_edge": 4096},
        ),
        video_processor=Qwen3VLVideoProcessor(),
    )
    config = Qwen3_5Config(
        image_token_id=4,
        video_token_id=6,
        vision_start_token_id=3,
        vision_end_token_id=5,
        text_config={
            "vocab_size": 32,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "linear_num_key_heads": 1,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "layer_types": ["linear_attention", "full_attention"],
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
                "mrope_section": [2, 1, 1],
            },
        },
        vision_config={
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "patch_size": 4,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "out_hidden_size": 32,
            "num_position_embeddings": 64,
        },
    )
    torch.manual_seed(3)
    model = Qwen3_5ForConditionalGeneration(config).eval()
    directory = tmp_path_factory.mktemp("target")
    model.save_pretrained(directory)
    processor.save_pretrained(directory)
    return directory, model, processor


def test_capture_matches_full_vlm(tmp_path, images, tiny_target, monkeypatch):
    from PIL import Image
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    directory, model, processor = tiny_target
    source, output = tmp_path / "rows", tmp_path / "captures"
    answer = "red blue " * 10
    row = {
        "images": [p.name for p in images],
        "prompt": "Read chart",
        "response": answer,
    }
    Image.new("RGB", (24, 16), "green").save(tmp_path / "green.png")
    changed = {**row, "images": ["green.png", images[1].name]}
    source.write_text(json.dumps(row) + "\n" + json.dumps(changed))
    cli(
        "-m",
        "linear_spec.data.multimodal",
        "--input",
        source,
        "--output",
        output,
        "--model",
        directory,
        "--ids",
        "1",
        "0",
        "--chunk-size",
        "7",
    )
    path = output / "hs_0.safetensors"
    with safe_open(path, framework="pt") as f:
        assert json.loads(f.metadata()["capture_ids"]) == [1, 0]
    data = load_file(path)

    # A normal forward computes M-RoPE itself and projects all logits at once.
    # The tiny whitespace tokenizer has no merges across the answer boundary.
    for name in ("torch_chunk_gated_delta_rule", "causal_conv1d_fn"):
        monkeypatch.setattr(qwen, name, inspect.unwrap(getattr(qwen, name)))
    with Image.open(images[0]) as a, Image.open(images[1]) as b:
        features = processor(
            images=[a, b],
            text=mm.render_prompt("Read chart", 2) + answer,
            add_special_tokens=False,
            return_tensors="pt",
        )
    with torch.inference_mode():
        ref = model(**features, output_hidden_states=True, use_cache=False)
        positions, delta = model.model.get_rope_index(**features)
    assert torch.equal(data["token_ids"], features.input_ids[0])
    assert data["loss_mask"].tolist() == [0] * 27 + [1] * 20
    assert torch.equal(data["target_ids"], ref.logits[0].argmax(-1))
    expected = torch.stack([ref.hidden_states[i][0] for i in (1, 0)], dim=1)
    torch.testing.assert_close(data["aux_hidden_states"], expected.bfloat16())
    assert data["image_grid_thw"].tolist() == [[1, 4, 6], [1, 8, 4]]
    assert torch.equal(data["mrope_positions"], positions[:, 0])
    assert data["mrope_position_delta"].tolist() == [delta.item()] == [-7]
    assert data["mrope_positions"][:, -1].tolist() == [39, 39, 39]
    assert data["mrope_positions"][:, 4].tolist() == [3, 3, 4]

    # Changing only the first image must affect just its six merged patches at
    # the input of decoder layer zero. No change in text or position explains it.
    other = load_file(output / "hs_1.safetensors")
    for key in ("token_ids", "mrope_positions", "image_grid_thw"):
        assert torch.equal(data[key], other[key])
    different = data["aux_hidden_states"][:, 1] != other["aux_hidden_states"][:, 1]
    assert different.any(dim=-1).nonzero().flatten().tolist() == list(range(3, 9))

    batch = read_capture(path, [0, 1])
    assert torch.equal(batch["position_ids"], positions.transpose(0, 1))
    assert anchor_positions(batch["loss_mask"], 16).tolist() == [27, 28, 29, 30]


def test_capture_length_and_mask_guards(tmp_path, images, tiny_target):
    _, model, processor = tiny_target
    row = {"images": [images[0].name], "prompt": "Read", "response": "blue"}
    with pytest.raises(ValueError, match="at least 17"):
        mm.capture_document(model, processor, row, [0], base=tmp_path)
    with pytest.raises(ValueError, match="Expanded sequence"):
        mm.capture_document(
            model,
            processor,
            row,
            [0],
            base=tmp_path,
            min_response_tokens=1,
            seq_length=10,
        )
    with pytest.raises(ValueError, match="control tokens"):
        mm.capture_document(
            model, processor, {**row, "response": "<|image_pad|>"}, [0], base=tmp_path
        )
