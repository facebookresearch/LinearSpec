# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Launch a local, single-GPU SGLang server for greedy decoding."""

from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
from importlib.metadata import version
from pathlib import Path

from . import overlay
from .prepare import read_config


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--method",
        choices=("linearspec", "dflash", "dspark", "stock-dflash", "plain"),
        required=True,
    )
    p.add_argument(
        "--target", type=Path, required=True, help="Local Qwen3.5 model and tokenizer"
    )
    p.add_argument(
        "--draft",
        type=Path,
        help="Training draft for LinearSpec; converted DFLASH directory for baselines",
    )
    p.add_argument(
        "--stub",
        type=Path,
        help="LinearSpec only: local DFLASH checkpoint for worker initialization",
    )
    p.add_argument(
        "--token-rank",
        type=Path,
        help="LinearSpec only: response token ordering in safetensors format",
    )
    p.add_argument(
        "--multimodal",
        action="store_true",
        help="Use multimodal speculative hooks and the LinearSpec M-RoPE offset",
    )
    p.add_argument("--context-length", type=int, default=40960)
    p.add_argument("--mem-fraction-static", type=float, default=0.75)
    p.add_argument("--max-running-requests", type=int, default=1)
    p.add_argument("--port", type=int, default=30000)
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Check local configuration and print launch arguments without starting SGLang",
    )
    return p


def _model(path: Path | None, flag: str, *, single: bool = False) -> Path:
    if path is None or not (path / "config.json").is_file():
        raise ValueError(
            f"{flag} must name a local model directory containing config.json"
        )
    if not (path / "model.safetensors").is_file():
        if single:
            raise ValueError(
                f"{flag} requires a single model.safetensors; sharded drafts are not supported for this method"
            )
        index = path / "model.safetensors.index.json"
        if not index.is_file():
            raise ValueError(f"{flag} requires local safetensors weights")
        shards = set(json.loads(index.read_text())["weight_map"].values())
        if not shards or not all((path / name).is_file() for name in shards):
            raise ValueError(f"{flag} has an incomplete safetensors index")
    return path.resolve()


def _check_dspark(draft: Path, vocab: int) -> None:
    from safetensors import safe_open

    with safe_open(draft / "model.safetensors", framework="pt") as weights:
        for key in ("markov.markov_w1.weight", "markov.markov_w2.weight"):
            if key not in weights.keys() or weights.get_slice(key).get_shape() != [
                vocab,
                256,
            ]:
                raise ValueError(f"DSpark requires {key} with shape [{vocab}, 256]")


def server_config(args: argparse.Namespace) -> tuple[list[str], dict[str, str]]:
    if not (1 <= args.port <= 65535 and 16 < args.context_length <= 262144 - 16):
        raise ValueError("Invalid server port or context length")
    if not 0 < args.mem_fraction_static < 1 or args.max_running_requests < 1:
        raise ValueError(
            "Require 0 < memory fraction < 1 and a positive number of requests"
        )
    target_path = _model(args.target, "--target")
    target = read_config(target_path)
    if target.get("model_type") != "qwen3_5_text" or (
        target["hidden_size"],
        target["num_hidden_layers"],
    ) not in {(2048, 24), (2560, 32), (4096, 32)}:
        raise ValueError("Expected a dense Qwen3.5 2B, 4B or 9B target")
    method = args.method
    env = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "LINEAR_SPEC_METHOD": method,
        "LINEAR_SPEC_TARGET": str(target_path),
        "LINEAR_SPEC_MULTIMODAL": str(int(args.multimodal)),
        "LINEAR_SPEC_MROPE": str(int(method == "linearspec" and args.multimodal)),
        "LINEAR_SPEC_DFLASH_HEAD": "dspark" if method == "dspark" else "full",
    }
    argv = [
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--model-path",
        str(target_path),
        "--attention-backend",
        "flashinfer",
        "--dtype",
        "bfloat16",
        "--disable-radix-cache",
        "--chunked-prefill-size",
        "8192",
        "--context-length",
        str(args.context_length),
        "--mem-fraction-static",
        str(args.mem_fraction_static),
        "--max-running-requests",
        str(args.max_running_requests),
    ]
    if method != "linearspec" and (args.stub or args.token_rank):
        raise ValueError("Only LinearSpec uses --stub and --token-rank")
    if method == "plain":
        if args.draft:
            raise ValueError("Plain decoding takes no draft")
        return argv, env
    draft = _model(args.draft, "--draft", single=method in ("linearspec", "dspark"))
    if method == "linearspec":
        if not args.token_rank or not args.token_rank.is_file():
            raise ValueError("--token-rank must be a local safetensors file")
        cfg = read_config(draft)
        if cfg.get("top_layers") != list(
            range(target["num_hidden_layers"] - 4, target["num_hidden_layers"])
        ) or not cfg.get("markov_pointer"):
            raise ValueError(
                "Expected a trained LinearSpec lift/pointer draft for this target"
            )
        from .checkpoints import load_subset

        load_subset(str(args.token_rank), target["vocab_size"])
        if (
            cfg.get("transformer_layer_config", {}).get("hidden_size")
            != target["hidden_size"]
        ):
            raise ValueError("LinearSpec and target hidden widths differ")
        env.update(
            LINEAR_SPEC_GDN_CKPT=str(draft),
            LINEAR_SPEC_TOKEN_RANK=str(args.token_rank.resolve()),
        )
        draft = _model(args.stub, "--stub")
    elif method == "dspark":
        _check_dspark(draft, target["vocab_size"])
        env["LINEAR_SPEC_DSPARK_CKPT"] = str(draft)
    cfg = read_config(draft)
    if cfg.get("dflash_config", {}).get("block_size") != 16 or any(
        cfg.get(k) != target[k] for k in ("hidden_size", "vocab_size")
    ):
        raise ValueError(
            "Expected a matching SGLang DFLASH directory with block_size=16; run runtime.prepare baseline first"
        )
    if (
        cfg.get("num_target_layers", target["num_hidden_layers"])
        != target["num_hidden_layers"]
    ):
        raise ValueError("Wrong target depth in DFLASH config")
    argv += [
        "--speculative-algorithm",
        "DFLASH",
        "--speculative-draft-attention-backend",
        "flashinfer",
        "--speculative-draft-model-path",
        str(draft),
    ]
    return argv, env


def main() -> None:
    p = parser()
    args = p.parse_args()
    try:
        argv, env = server_config(args)
    except (ValueError, OSError, KeyError) as exc:
        p.error(str(exc))
    if args.dry_run:
        print(json.dumps({"args": argv, "environment": env}, indent=2))
        return
    if version("sglang").split("+")[0] != "0.5.21":
        p.error("The worker overlay requires sglang==0.5.21")
    os.environ.update(env)
    overlay.install()
    # Retain the launch script as the multiprocessing entry point. Spawned
    # workers must install the same hooks before importing SGLang classes.
    sys.argv = ["sglang.launch_server", *argv]
    runpy.run_module("sglang.launch_server", run_name="__main__")


if __name__ == "__mp_main__":
    overlay.install()
elif __name__ == "__main__":
    main()
