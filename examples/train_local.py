# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Fit, train and evaluate a short LinearSpec run with a local Qwen3.5 model."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import runpy
import sys
import time
from dataclasses import asdict
from importlib.util import find_spec
from multiprocessing.connection import Connection
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPTH = {"linearspec-2b": 24, "linearspec-4b": 32, "linearspec-9b": 32}
BLOCK = 16
RANK = 256
FIT_ANCHORS = 192


def check_inputs(args: argparse.Namespace) -> dict:
    """Fail before loading a model or creating outputs, including on split overlap."""
    from linear_spec.data._io import json_rows
    from linear_spec.data.regen_filter import keep, validate
    from linear_spec.speculators_ext.arms import validate_arm_width
    from linear_spec.speculators_ext.mask_token import resolve_mask_token_id

    work = args.work_dir
    if work.exists() or work.is_symlink():
        raise ValueError(f"Choose a new --work-dir; {work} already exists")
    if not args.model.is_dir():
        raise ValueError(f"Expected a local --model directory: {args.model}")
    if work.resolve().is_relative_to(args.model.resolve()):
        raise ValueError("Place --work-dir outside --model")
    if args.train.samefile(args.eval):
        raise ValueError("--train and --eval must be different files")
    config = json.loads((args.model / "config.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Expected a JSON object in config.json")
    text = config.get("text_config", config)
    depth = DEPTH[args.arm]
    if (
        not isinstance(text, dict)
        or text.get("model_type") != "qwen3_5_text"
        or text.get("num_hidden_layers") != depth
    ):
        raise ValueError(f"{args.arm} requires a dense {depth}-layer Qwen3.5 target")
    validate_arm_width(args.arm, text)
    vocab = text.get("vocab_size")
    if not isinstance(vocab, int) or vocab < 1:
        raise ValueError("Expected a positive vocab_size in the text config")
    if not any(
        (args.model / name).is_file()
        for name in ("model.safetensors", "model.safetensors.index.json")
    ):
        raise ValueError("Expected local safetensors weights or an index in --model")

    # Validate the actual tokenizer before capture and pass the resolved ID
    # through to the training worker. Text-only runs never load AutoProcessor.
    if (args.mask_token_id is None or args.prompt is not None) and find_spec(
        "transformers"
    ) is None:
        raise ValueError(
            "Missing transformers. See docs/setup.md for training dependencies."
        )
    args.mask_token_id = resolve_mask_token_id(
        args.model, vocab, args.mask_token_id, require_tokenizer=args.prompt is not None
    )

    training_keys = set()
    counts = {}
    fit = 0
    for split, path in (("train", args.train), ("eval", args.eval)):
        docs = anchors = 0
        for row in json_rows([path], validate):
            docs += 1
            ids, mask = row["input_ids"], row["loss_mask"]
            where = f"{path}, document {docs}"
            if reason := keep(row, max_total_tokens=8192):
                raise ValueError(f"{where}: {reason}; filter the input first")
            if max(ids) >= vocab:
                raise ValueError(f"{where}: token ID outside the target vocabulary")
            # Fitting includes the last complete block; train/eval stop one earlier.
            eligible = sum(mask) - BLOCK
            if eligible < 1:
                raise ValueError(f"{where}: need at least 17 completion tokens")
            anchors += eligible
            # Keep digests rather than retaining every document in memory. A new
            # response to a training prompt still isn't a held-out example.
            keys = {
                ("tokens", hashlib.sha256(json.dumps(tokens).encode()).digest())
                for tokens in (ids, ids[: mask.index(1)])
            }
            for field in ("id", "primary_id"):
                if row.get(field) is not None:
                    keys.add(("id", str(row[field])))
            if split == "train":
                training_keys.update(keys)
                fit += min(FIT_ANCHORS, eligible + 1)
            elif not training_keys.isdisjoint(keys):
                raise ValueError(f"{where}: train/eval overlap in prompt, tokens or ID")
        if not docs:
            raise ValueError(f"No documents in {path}")
        counts[split] = {"documents": docs, "anchors": anchors}
    if fit <= RANK:
        raise ValueError(
            f"Need at least {RANK + 1} training anchors for the fit; found {fit} "
            f"(up to {FIT_ANCHORS} per document). Add more training documents."
        )
    return counts


def _worker(entry: str, argv: list[str], device: str, result: Connection) -> None:
    """Report the actual training backend and the stage's own CUDA peak."""
    if device == "cuda":
        import torch

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(
            including_emulation=False
        ):
            raise SystemExit(
                "--device cuda needs a visible GPU with native BF16 support"
            )
    sys.argv = [entry, *argv]
    stats = {}
    if entry == "linear_spec.speculators_ext.train":
        from linear_spec.speculators_ext.train import main as train

        selected = train(
            argv, default_arms=ROOT / "configs/e3/arms.json", reference_ce_rows=64
        )
        stats.update(asdict(selected))
    elif entry.endswith(".py"):
        runpy.run_path(str(ROOT / entry), run_name="__main__")
    else:
        runpy.run_module(entry, run_name="__main__")
    peak = None
    if device == "cuda":
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
    result.send({**stats, "peak_cuda_allocated_bytes": peak})


def run_stage(name: str, entry: str, device: str, **options) -> dict:
    argv = ["--device", device]
    for key, value in options.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, list):
            argv.extend([flag, *map(str, value)])
        elif value is not None:
            argv.append(f"{flag}={value}")

    # Release the target before fitting/training, and isolate CPU capture from
    # optional GPU kernels that Transformers selects at import time.
    ctx = mp.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    with reader, writer:
        process = ctx.Process(target=_worker, args=(entry, argv, device, writer))
        print(f"[{name}] starting", flush=True)
        start = time.perf_counter()
        process.start()
        writer.close()
        process.join()
        elapsed = time.perf_counter() - start
        if process.exitcode != 0:
            raise SystemExit(
                f"[{name}] failed after {elapsed:.2f}s (exit {process.exitcode})"
            )
        stats = {"elapsed_seconds": round(elapsed, 3), **reader.recv()}
    print(f"[{name}] {json.dumps(stats)}", flush=True)
    return stats


def pipeline(args: argparse.Namespace, counts: dict) -> None:
    from linear_spec.data._io import json_rows
    from linear_spec.eval.tau import greedy_al, summarize
    from linear_spec.lift import capture_layers

    work = args.work_dir
    layers = capture_layers(DEPTH[args.arm])
    stages = {}

    def stage(name, entry, **options):
        stages[name] = run_stage(name, entry, args.device, **options)

    captures = work / "captures"
    held_out = work / "eval-captures"
    lift = work / "lift.pt"
    draft = work / "short"
    anchors = work / "anchors.jsonl"
    capture = "linear_spec.data.capture"
    stage(
        "capture_train",
        capture,
        model=args.model,
        input=args.train,
        output=captures,
        ids=layers,
    )
    stage(
        "fit",
        "scripts/fit_lift.py",
        model=args.model,
        captures=captures,
        output=lift,
        rank=RANK,
        anchors=FIT_ANCHORS,
        seed=args.seed,
    )
    stage(
        "train",
        "linear_spec.speculators_ext.train",
        backend=args.backend,
        model=args.model,
        arm=args.arm,
        captures=captures,
        lift_init=lift,
        output=draft,
        mask_token_id=args.mask_token_id,
        max_steps=args.max_steps,
        max_anchors=args.max_anchors,
        ce_rows=args.ce_rows,
        seed=args.seed,
        log_every=1,
    )
    # Held-out labels do not even exist until the draft is on disk.
    stage(
        "capture_eval",
        capture,
        model=args.model,
        input=args.eval,
        output=held_out,
        ids=layers,
    )
    stage(
        "evaluate",
        "linear_spec.eval.evaluate",
        checkpoint=draft,
        verifier=args.model,
        data=held_out,
        anchors=args.eval_anchors,
        out=anchors,
    )
    records = list(json_rows([anchors]))
    if len(records) != counts["eval"]["anchors"]:
        raise SystemExit("Evaluation did not cover every held-out anchor")
    if args.prompt is not None:
        stage(
            "generate",
            "linear_spec.runtime.reference",
            target=args.model,
            draft=draft,
            prompt=args.prompt,
            max_new=args.max_new,
        )
    options = {k: v for k, v in vars(args).items() if k != "prompt"}
    options["ce_rows"] = stages["train"]["ce_rows"]
    report = {
        "options": options,
        "capture_ids": layers,
        "splits": counts,
        "stages": stages,
        "anchors": summarize(records)["all"],
        "greedy": greedy_al(records)["all"],
    }
    with (work / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, default=str, allow_nan=False)
        stream.write("\n")
    print(f"Done. Draft: {draft} | Report: {work / 'report.json'}")


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def local_path(value: str) -> Path:
    return Path(value).expanduser().absolute()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=local_path, required=True, help="Local Qwen3.5 directory"
    )
    parser.add_argument("--arm", choices=DEPTH, required=True)
    parser.add_argument(
        "--train", type=local_path, required=True, help="Tokenized training JSONL"
    )
    parser.add_argument(
        "--eval", type=local_path, required=True, help="Disjoint held-out JSONL"
    )
    parser.add_argument(
        "--work-dir", type=local_path, required=True, help="New run directory"
    )
    parser.add_argument(
        "--device", choices=("cuda", "cpu"), default="cuda", help="Default: cuda"
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Fit and training seed (default: 0)"
    )
    parser.add_argument(
        "--mask-token-id", type=int, help="Override the tokenizer mask ID"
    )
    parser.add_argument(
        "--max-steps",
        type=positive,
        default=2,
        help="Update cap for one epoch (default: 2)",
    )
    parser.add_argument(
        "--max-anchors",
        type=positive,
        default=8,
        help="Anchors per update (default: 8)",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "paper", "reference"),
        default="auto",
        help="Training only: auto uses paper for supported CUDA LinearSpec drafts and aligned CE chunks, otherwise reference",
    )
    parser.add_argument(
        "--ce-rows",
        type=positive,
        help="CE chunk size: paper uses multiples of 16 (default 2048); reference defaults to 64",
    )
    parser.add_argument(
        "--eval-anchors",
        type=positive,
        default=8,
        help="Blocks per eval forward (default: 8)",
    )
    parser.add_argument("--prompt", help="Also run reference decoding on this raw text")
    parser.add_argument(
        "--max-new",
        type=positive,
        default=8,
        help="Reference generation limit (default: 8)",
    )
    args = parser.parse_args()
    if not 0 <= args.seed < 2**63:
        parser.error("--seed must be a nonnegative 63-bit integer")
    if args.prompt == "":
        parser.error("--prompt must not be empty")
    if args.backend == "paper":
        if args.device != "cuda":
            parser.error("--backend paper requires --device cuda")
        if args.ce_rows is not None and args.ce_rows % 16:
            parser.error("--backend paper requires --ce-rows to be a multiple of 16")

    sys.path.insert(0, str(ROOT / "src"))
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    if args.device == "cpu":
        os.environ.update(
            CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"
        )
    try:
        counts = check_inputs(args)
        for package in ("torch", "transformers", "speculators"):
            if find_spec(package) is None:
                parser.error(
                    f"Missing {package}. See docs/setup.md for training dependencies."
                )
        args.work_dir.mkdir(parents=True)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    pipeline(args, counts)


if __name__ == "__main__":
    main()
