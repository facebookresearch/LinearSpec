# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Check single-worker scheduling and compare Gloo updates to serial gradients."""

from __future__ import annotations

import json
import math
import os
import random
import runpy
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from linear_spec.speculators_ext.distributed import Workers

ROOT = Path(__file__).resolve().parents[2]
LAYERS = list(range(19, 24))


def test_drop_partial_group_without_padding():
    files = [Path(str(i)) for i in range(11)]
    rng = random.Random(7)
    for _ in range(3):
        rng.shuffle(files)
        shards = [Workers("cpu", rank, 3).shard(files) for rank in range(3)]
        assert [p for group in zip(*shards, strict=True) for p in group] == files[:9]
    assert Workers("cpu").shard(files) == files


def _cli(*args, fails=False):
    result = subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        env=dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            HF_HUB_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            GLOO_SOCKET_IFNAME="lo",
        ),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert (result.returncode != 0) == fails, result.stdout + result.stderr
    if fails:
        return result.stderr
    return [
        json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")
    ]


def _launch(root, output, *options, fails=False):
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo is required for the two-process CPU test")
    return _cli(
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        "--nproc-per-node=2",
        "scripts/train/train.py",
        "--device",
        "cpu",
        "--model",
        root / "verifier",
        "--captures",
        root / "docs",
        "--output",
        root / output,
        "--epochs",
        "1",
        "--max-anchors",
        "4",
        "--ce-rows",
        "13",
        "--log-every",
        "1",
        "--seed",
        "0",
        *options,
        fails=fails,
    )


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    pytest.importorskip("speculators")
    root = tmp_path_factory.mktemp("ddp")
    with torch.random.fork_rng(devices=[]):
        runpy.run_path(str(ROOT / "examples/quickstart.py"))["make_inputs"](root)
    rows = root / "train.jsonl"
    with rows.open("a", encoding="utf-8") as stream:
        row = {"input_ids": list(range(3, 32)), "loss_mask": [0] * 8 + [1] * 21}
        stream.write(json.dumps(row) + "\n")
    model = root / "verifier"
    captures = root / "captures"
    _cli(
        "-m",
        "linear_spec.data.capture",
        "--input",
        rows,
        "--output",
        captures,
        "--model",
        model,
        "--ids",
        *map(str, LAYERS),
        "--device",
        "cpu",
    )
    _cli(
        "scripts/fit_lift.py",
        "--captures",
        captures,
        "--model",
        model,
        "--output",
        root / "lift.pt",
        "--device",
        "cpu",
    )
    docs = root / "docs"
    docs.mkdir()
    # Five eligible documents (one to five anchors), one too short and one
    # empty. The two ranks must not pad the odd tail or skip independently.
    for i, length in enumerate((25, 26, 27, 28, 29, 16, 0)):
        data = load_file(captures / f"hs_{i % 5}.safetensors")
        save_file(
            {key: tensor[:length] for key, tensor in data.items()},
            docs / f"{i}.safetensors",
            metadata={"capture_ids": json.dumps(LAYERS)},
        )
    return root


def _single(root, captures, output, *options):
    from linear_spec.speculators_ext.train import main

    with torch.random.fork_rng(devices=[]):
        main(
            [
                "--model",
                str(root / "verifier"),
                "--captures",
                str(captures),
                "--output",
                str(output),
                "--arm",
                "linearspec-2b",
                "--lift-init",
                str(root / "lift.pt"),
                "--mask-token-id",
                "511",
                "--epochs",
                "2",
                "--log-every",
                "1",
                "--seed",
                "1",
                *options,
            ],
            default_arms=ROOT / "configs/e3/arms.json",
        )


@pytest.mark.parametrize("max_steps", [None, 3])
def test_single_worker_schedule_ignores_short_captures(
    tiny, tmp_path, capsys, max_steps
):
    steps = max_steps or 4
    options = [] if max_steps is None else ["--max-steps", str(max_steps)]
    docs = tmp_path / "docs"
    docs.mkdir()
    for i in (0, 1):
        (docs / f"{i}.safetensors").hardlink_to(tiny / "docs" / f"{i}.safetensors")

    def run(output, skipped):
        _single(tiny, docs, output, *options)
        logs = [
            json.loads(line)
            for line in capsys.readouterr().out.splitlines()
            if line.startswith("{")
        ]
        assert logs.pop() == {
            "steps": steps,
            "skipped_documents": skipped,
            "output": str(output),
        }
        return logs, load_file(output / "model.safetensors")

    reference, weights = run(tmp_path / "valid", 0)
    # One and two anchors identify the documents. Seed 1 swaps them each epoch.
    assert [row["anchors"] for row in reference] == [2, 1, 1, 2][:steps]
    assert [row["epoch"] for row in reference] == [1, 1, 2, 2][:steps]
    assert [row["lr"] for row in reference] == pytest.approx(
        [8.5e-4 * (1 + math.cos(math.pi * i / steps)) / 2 for i in range(steps)]
    )
    # No anchor before the last block, even with 24 tokens (8 prompt + 16).
    for i, length in enumerate((16, 24)):
        data = load_file(docs / f"{i}.safetensors")
        save_file(
            {key: tensor[:length] for key, tensor in data.items()},
            docs / f"short_{i}.safetensors",
            metadata={"capture_ids": json.dumps(LAYERS)},
        )
    mixed, actual = run(tmp_path / "mixed", 2)
    assert mixed == reference
    torch.testing.assert_close(actual, weights, rtol=0, atol=0)


def test_single_worker_rejects_all_short_and_malformed(tiny, tmp_path):
    output = tmp_path / "out"
    short = tmp_path / "short.safetensors"
    data = load_file(tiny / "docs/5.safetensors")
    save_file(data, short, metadata={"capture_ids": json.dumps(LAYERS)})
    with pytest.raises(ValueError, match="No eligible anchors"):
        _single(tiny, tmp_path, output)
    assert not output.exists()

    (tmp_path / "valid.safetensors").hardlink_to(tiny / "docs/0.safetensors")
    data["target_ids"][0] = -1
    save_file(data, short, metadata={"capture_ids": json.dumps(LAYERS)})
    with pytest.raises(ValueError, match="invalid vocabulary indices"):
        _single(tiny, tmp_path, output)
    assert not output.exists()


def _serial_reference(root, logs):
    from linear_spec.speculators_ext.arms import config_for_arm
    from linear_spec.speculators_ext.model import LinearSpecDraftModel
    from linear_spec.speculators_ext.train import optimizer_for, read_capture

    torch.manual_seed(0)
    config = config_for_arm(
        str(root / "verifier"),
        ROOT / "configs/e3/arms.json",
        "linearspec-2b",
        lift_init=root / "lift.pt",
        mask_token_id=511,
        device="cpu",
    )
    model = LinearSpecDraftModel(config)
    model.load_verifier_weights()
    model.train()
    model.gradient_checkpointing_enable()
    optimizer = optimizer_for(model, 8.5e-4)
    files = [root / "docs" / f"{i}.safetensors" for i in range(5)]
    random.Random(0).shuffle(files)
    streams = [torch.Generator().manual_seed(rank).get_state() for rank in range(2)]
    for step, scale in enumerate((1.0, 0.5)):
        for group, multiplier in zip(
            optimizer.param_groups, (1.0, config.top_lr_scale)
        ):
            group["lr"] = 8.5e-4 * scale * multiplier
        optimizer.zero_grad(set_to_none=True)
        mean_loss = 0.0
        anchors = correct = slots = 0
        for rank in range(2):
            batch = read_capture(files[2 * step + rank], config)
            batch["hidden_states"] = batch["hidden_states"].float()
            count = min(4, int(batch["loss_mask"][0, :-16].sum()))
            torch.set_rng_state(streams[rank])
            _, loss, metrics = model(**batch, max_anchors=count, ce_rows=13)
            (loss / 2).backward()
            streams[rank] = torch.get_rng_state()
            mean_loss += loss.item() / 2
            anchors += count
            correct += int(metrics["full_acc_sum"])
            slots += int(metrics["full_acc_total"])
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        assert logs[step] == pytest.approx(
            {
                "epoch": 1,
                "step": step + 1,
                "world_size": 2,
                "loss": mean_loss,
                "lr": 8.5e-4 * scale,
                "anchors": anchors,
                "supervised_slots": slots,
                "accuracy": correct / slots,
            }
        )
    return model


def test_two_ranks_match_mean_and_continue(tiny):
    from linear_spec.speculators_ext.model import LinearSpecDraftModel

    logs = _launch(
        tiny,
        "first",
        "--arm",
        "linearspec-2b",
        "--lift-init",
        tiny / "lift.pt",
        "--mask-token-id",
        "511",
    )
    # No step cap: the five eligible documents, not all seven files, must set
    # the two-update learning-rate horizon for this epoch.
    assert len(logs) == 3  # Two updates and one summary, not one copy per rank.
    assert logs[-1] == {
        "steps": 2,
        "world_size": 2,
        "skipped_documents": 2,
        "dropped_per_epoch": 1,
        "documents_trained": 4,
        "output": str(tiny / "first"),
    }
    with torch.random.fork_rng(devices=[]):
        expected = _serial_reference(tiny, logs)
    restored = LinearSpecDraftModel.from_pretrained(
        tiny / "first", verifier=str(tiny / "verifier")
    )
    assert restored.config.top_lift_init is None
    torch.testing.assert_close(
        restored.state_dict(), expected.state_dict(), rtol=1e-5, atol=1e-6
    )
    continued = _launch(
        tiny, "next", "--init-draft", tiny / "first", "--max-steps", "1"
    )
    assert continued[-1]["steps"] == 1
    assert continued[0]["lr"] == 8.5e-4
    saved = load_file(tiny / "next/model.safetensors")
    assert not torch.equal(saved["top_lift_enc.weight"], restored.top_lift_enc.weight)


def test_rank_local_read_error_stops_both_workers(tiny, tmp_path):
    # Seed 0 shuffles [0,1,2,3,4] to [2,1,0,4,3]. Rank 1 alone sees the bad ID.
    bad = tmp_path / "bad"
    bad.mkdir()
    for file in (tiny / "docs").iterdir():
        data = load_file(file)
        if file.name == "1.safetensors":
            data["target_ids"][0] = -1
        save_file(data, bad / file.name, metadata={"capture_ids": json.dumps(LAYERS)})
    error = _launch(
        tiny,
        "failed",
        "--captures",
        bad,
        "--arm",
        "linearspec-2b",
        "--lift-init",
        tiny / "lift.pt",
        "--mask-token-id",
        "511",
        fails=True,
    )
    assert "rank 1, reading" in error and "invalid vocabulary indices" in error
    assert not (tiny / "failed").exists()
