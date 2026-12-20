# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Train and evaluate a tiny LinearSpec draft on CPU, entirely offline."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MASK_TOKEN_ID = 511


def make_inputs(work: Path) -> None:
    import torch
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    torch.manual_seed(7)
    # Keep the 2B recipe's layer layout, but shrink the widths and vocabulary.
    config = Qwen3_5TextConfig(
        vocab_size=MASK_TOKEN_ID + 1,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=24,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        tie_word_embeddings=True,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [2, 3, 3],
        },
    )
    Qwen3_5ForCausalLM(config).eval().save_pretrained(work / "verifier")

    # Four documents give the rank-256 fit more than 256 training anchors.
    mask = [0] * 8 + [1] * 120
    for split, count in (("train", 4), ("eval", 1)):
        with (work / f"{split}.jsonl").open("x", encoding="utf-8") as stream:
            for _ in range(count):
                ids = torch.randint(3, MASK_TOKEN_ID, (len(mask),)).tolist()
                stream.write(json.dumps({"input_ids": ids, "loss_mask": mask}) + "\n")


def run(*args: str | Path) -> None:
    # CPU capture needs a fresh interpreter before any GPU extensions load.
    subprocess.run([sys.executable, *args, "--device", "cpu"], cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work-dir", required=True, type=Path, help="New run directory"
    )
    work = parser.parse_args().work_dir.expanduser().absolute()
    try:
        work.mkdir(parents=True)
    except FileExistsError:
        parser.error(f"Choose a new --work-dir; {work} already exists")

    # Run the commands against this checkout, even without an editable install.
    source = str(ROOT / "src")
    if existing := os.environ.get("PYTHONPATH"):
        source += os.pathsep + existing
    os.environ.update(
        PYTHONPATH=source,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
    )
    print("Creating a random Qwen3.5 verifier and synthetic token IDs", flush=True)
    make_inputs(work)
    model = work / "verifier"
    train = work / "captures"
    held_out = work / "eval-captures"
    lift = work / "lift.pt"
    draft = work / "draft"

    for split, output in (("train", train), ("eval", held_out)):
        print(f"Capturing {split} documents", flush=True)
        run(
            "-m",
            "linear_spec.data.capture",
            "--model",
            model,
            "--input",
            work / f"{split}.jsonl",
            "--output",
            output,
            "--ids",
            *map(str, range(19, 24)),
        )

    print("Fitting the entry projection on training captures", flush=True)
    run("scripts/fit_lift.py", "--model", model, "--captures", train, "--output", lift)
    print("Training linearspec-2b with the tiny verifier", flush=True)
    run(
        "scripts/train/train.py",
        "--arm",
        "linearspec-2b",
        "--model",
        model,
        "--captures",
        train,
        "--lift-init",
        lift,
        "--mask-token-id",
        str(MASK_TOKEN_ID),
        "--max-anchors",
        "8",
        "--log-every",
        "1",
        "--output",
        draft,
    )
    print("Reloading the draft and evaluating the held-out document", flush=True)
    run(
        "-m",
        "linear_spec.eval.evaluate",
        "--checkpoint",
        draft,
        "--verifier",
        model,
        "--data",
        held_out,
        "--anchors",
        "16",
        "--out",
        work / "anchors.jsonl",
    )
    print(f"Done. Draft: {draft} | Held-out results: {work / 'anchors.jsonl'}")


if __name__ == "__main__":
    main()
