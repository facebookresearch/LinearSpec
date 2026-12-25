# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Launch a local, single-GPU SGLang server for greedy decoding."""

from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from . import overlay
from .hardware import fused_arch
from .prepare import STUB_MARKER, prepare_stub, stub_config, validate_target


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
        help="LinearSpec only: prepared stub or compatible DFLASH checkpoint "
        "(default: create a temporary initialization stub)",
    )
    p.add_argument(
        "--memory-efficient",
        action="store_true",
        help="LinearSpec only: share target vocabulary weights and skip the dummy stub KV pool",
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
    p.add_argument(
        "--head-backend",
        choices=("auto", "persistent", "torch"),
        default="auto",
        help="LinearSpec: auto selects persistent on full A100, or for 4B only on a full "
        "H100 96 GB with LINEAR_SPEC_EXPERIMENTAL_SM90=1. Otherwise it uses the "
        "experimental PyTorch head on native-BF16 NVIDIA GPUs. Batched drafting requires persistent.",
    )
    p.add_argument("--context-length", type=int, default=40960)
    p.add_argument("--mem-fraction-static", type=float, default=0.75)
    p.add_argument("--max-running-requests", type=int, default=1)
    p.add_argument(
        "--batched",
        action="store_true",
        help="Use experimental 4B kernels across requests on full A100 (or opted-in H100 for LinearSpec); "
        "set --max-running-requests to 2–32. Off by default.",
    )
    # Only eval.live_swap creates an isolated two-request experiment.
    p.add_argument("--pair-plan", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--port", type=int, default=30000)
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Check local configuration and print launch arguments without starting SGLang",
    )
    return p


def _model(
    path: Path | None,
    flag: str,
    *,
    single: bool = False,
    stub_target: dict[str, Any] | None = None,
) -> tuple[Path, dict[str, Any]]:
    if path is None or not (path / "config.json").is_file():
        raise ValueError(
            f"{flag} must name a local model directory containing config.json"
        )
    raw = json.loads((path / "config.json").read_text())
    cfg = raw.get("text_config", raw)
    if STUB_MARKER in raw or STUB_MARKER in cfg:
        if stub_target is None:
            raise ValueError("A LinearSpec initialization stub is only valid as --stub")
        # Reject modified configs and sidecars (e.g. SGLang's mask_embedding.pt,
        # which would overwrite a row of the target's embedding table).
        if raw != stub_config(stub_target) or set(path.iterdir()) != {
            path / "config.json"
        }:
            raise ValueError(
                "Invalid --stub for this target; rerun runtime.prepare stub"
            )
        return path.resolve(), cfg
    if stub_target is not None and (path / "mask_embedding.pt").exists():
        raise ValueError(
            "Remove --stub or choose one without mask_embedding.pt: SGLang would "
            "overwrite a target embedding row even for an unused DFLASH runner"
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
    return path.resolve(), cfg


def _check_dspark(draft: Path, vocab: int) -> None:
    from safetensors import safe_open

    with safe_open(draft / "model.safetensors", framework="pt") as weights:
        for key in ("markov.markov_w1.weight", "markov.markov_w2.weight"):
            if key not in weights.keys() or weights.get_slice(key).get_shape() != [
                vocab,
                256,
            ]:
                raise ValueError(f"DSpark requires {key} with shape [{vocab}, 256]")


def _batch_capacity(args: argparse.Namespace, target: dict[str, Any]) -> int:
    """Keep the scheduler's limit independent of the largest graph bucket."""
    if not args.batched:
        return 1
    if args.method not in ("linearspec", "dflash", "dspark"):
        raise ValueError("--batched requires linearspec, dflash or dspark")
    if args.context_length > 141312:
        raise ValueError("--batched supports context lengths up to 141312")
    if args.head_backend == "torch":
        raise ValueError("--batched requires the persistent LinearSpec head")
    limit = args.max_running_requests
    if not 2 <= limit <= 32:
        raise ValueError("--batched requires --max-running-requests between 2 and 32")
    # The batched projection tiles, recurrent-state layout and copy heads are
    # specific to the dense 4B target used for the concurrency experiments.
    required = {
        "hidden_size": 2560,
        "intermediate_size": 9216,
        "num_hidden_layers": 32,
        "num_key_value_heads": 4,
        "num_attention_heads": 16,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "vocab_size": 248320,
    }
    for key, expected in required.items():
        if target.get(key) != expected:
            raise ValueError(f"--batched requires dense Qwen3.5-4B ({key}={expected})")
    rope = target.get("rope_parameters") or {}
    if rope.get("rope_type") != "default" or rope.get("partial_rotary_factor") != 0.25:
        raise ValueError("--batched expects default RoPE with 64 rotary dimensions")
    return 1 << (limit - 1).bit_length()


def server_config(
    args: argparse.Namespace, *, resolve_device: bool = False
) -> tuple[list[str], dict[str, str]]:
    """Build a CPU-only plan unless a real launch requests device selection."""
    if not (1 <= args.port <= 65535 and 16 < args.context_length <= 262144 - 16):
        raise ValueError("Invalid server port or context length")
    if not 0 < args.mem_fraction_static < 1 or args.max_running_requests < 1:
        raise ValueError(
            "Require 0 < memory fraction < 1 and a positive number of requests"
        )
    target_path, target = _model(args.target, "--target")
    validate_target(target)
    method = args.method
    if args.memory_efficient and method != "linearspec":
        raise ValueError("--memory-efficient requires --method linearspec")
    if args.pair_plan and (
        method != "linearspec"
        or args.batched
        or args.multimodal
        or args.max_running_requests != 2
        or not args.pair_plan.is_file()
        or target.get("hidden_size") != 2560
        or args.head_backend != "persistent"
    ):
        raise ValueError(
            "Live pairs require 4B text, persistent LinearSpec replay, two requests and a local plan"
        )
    capacity = _batch_capacity(args, target)
    env = {
        "LINEAR_SPEC_PAIR_PLAN": (
            str(args.pair_plan.resolve()) if args.pair_plan else ""
        ),
        "LINEAR_SPEC_MEMORY_EFFICIENT": str(int(args.memory_efficient)),
        "LINEAR_SPEC_BATCHED": str(int(args.batched)),
        "LINEAR_SPEC_BATCH_MAX": str(capacity),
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
    if method == "linearspec":
        env["LINEAR_SPEC_HEAD_BACKEND"] = (
            "persistent" if args.batched else args.head_backend
        )
    elif args.head_backend != "auto":
        raise ValueError("Only LinearSpec supports --head-backend")
    if method != "linearspec" and (args.stub or args.token_rank):
        raise ValueError("Only LinearSpec uses --stub and --token-rank")
    if method == "plain":
        if args.draft:
            raise ValueError("Plain decoding takes no draft")
        return argv, env
    draft, cfg = _model(
        args.draft, "--draft", single=method in ("linearspec", "dspark")
    )
    if method == "linearspec":
        if not args.token_rank or not args.token_rank.is_file():
            raise ValueError("--token-rank must be a local safetensors file")
        if cfg.get("top_layers") != list(
            range(target["num_hidden_layers"] - 4, target["num_hidden_layers"])
        ) or not cfg.get("markov_pointer"):
            raise ValueError(
                "Expected a trained LinearSpec lift/pointer draft for this target"
            )
        from .checkpoints import load_subset

        load_subset(str(args.token_rank), target["vocab_size"])
        layer = cfg.get("transformer_layer_config", {})
        if layer.get("hidden_size") != target["hidden_size"]:
            raise ValueError("LinearSpec and target hidden widths differ")
        if layer.get("vocab_size", target["vocab_size"]) != target["vocab_size"]:
            raise ValueError("LinearSpec and target vocabularies differ")
        if cfg.get("block_size", 16) != 16:
            raise ValueError("LinearSpec requires block_size=16")
        if args.batched and (
            cfg.get("lag_heads", 4) != 4 or cfg.get("lag_topk", 8) != 8
        ):
            raise ValueError("--batched expects four top-8 lag heads")
        env.update(
            LINEAR_SPEC_GDN_CKPT=str(draft),
            LINEAR_SPEC_TOKEN_RANK=str(args.token_rank.resolve()),
        )
        if args.stub is None:
            # Planning only: main materializes the directory for a real launch.
            draft, cfg = Path("<temporary-stub>"), stub_config(target)
        else:
            draft, cfg = _model(args.stub, "--stub", stub_target=target)
        if STUB_MARKER in cfg:
            argv += ["--speculative-draft-load-format", "dummy"]
        elif args.memory_efficient:
            raise ValueError(
                "--memory-efficient requires the default or prepared dummy stub"
            )
    elif args.batched and any(
        cfg.get(k) != n
        for k, n in (
            ("num_hidden_layers", 6),
            ("intermediate_size", 9216),
            ("head_dim", 128),
            ("num_attention_heads", 32),
            ("num_key_value_heads", 8),
        )
    ):
        raise ValueError("--batched requires the six-layer 4B DFlash or DSpark recipe")
    elif method == "dspark":
        _check_dspark(draft, target["vocab_size"])
        env["LINEAR_SPEC_DSPARK_CKPT"] = str(draft)
    dflash = cfg.get("dflash_config", {})
    if dflash.get("block_size") != 16 or any(
        cfg.get(k) != target[k] for k in ("hidden_size", "vocab_size")
    ):
        raise ValueError(
            "Expected a matching SGLang DFLASH directory with block_size=16, "
            "target hidden_size and vocab_size"
        )
    depth = target["num_hidden_layers"]
    if any(c.get("num_target_layers", depth) != depth for c in (cfg, dflash)):
        raise ValueError("Wrong target depth in DFLASH config")
    mask = dflash.get("mask_token_id", cfg.get("mask_token_id"))
    if mask is not None and (
        type(mask) is not int or not 0 <= mask < target["vocab_size"]
    ):
        raise ValueError("DFLASH mask_token_id must be in the target vocabulary")
    argv += [
        "--speculative-algorithm",
        "DFLASH",
        "--speculative-draft-attention-backend",
        "flashinfer",
        "--speculative-draft-model-path",
        str(draft),
    ]
    if resolve_device and not args.dry_run:
        if args.batched:
            # _batch_capacity has already required the full 4B layout.
            _check_fused_device(allow_sm90=method == "linearspec")
        elif method == "linearspec":
            env["LINEAR_SPEC_HEAD_BACKEND"] = select_head(
                args.head_backend, target=target
            )
    return argv, env


def _check_fused_device(*, allow_sm90: bool = True) -> int:
    import torch

    if not torch.cuda.is_available() or torch.version.hip is not None:
        raise ValueError(
            "Fused serving needs an NVIDIA CUDA device (full A100 by default); "
            "use --dry-run for configuration checks or see docs/reference.md for text generation"
        )
    return fused_arch(torch.cuda.get_device_properties(0), allow_sm90=allow_sm90)


def select_head(backend: str, *, target: dict[str, Any] | None = None) -> str:
    """Resolve per-request drafting. An SM90 opt-in alone cannot identify a 4B target."""
    import torch

    if backend in ("auto", "persistent"):
        try:
            arch = _check_fused_device()
        except ValueError:
            if backend == "persistent":
                raise
        else:
            # 4B and 9B both have 32 layers. Use the validated text config,
            # not the checkpoint directory name, layer count alone or stub.
            if arch != 90 or (
                target is not None
                and target.get("hidden_size") == 2560
                and target.get("num_hidden_layers") == 32
                and target.get("vocab_size") == 248320
            ):
                return "persistent"
            if backend == "persistent":
                raise ValueError(
                    "H100 persistent serving requires dense Qwen3.5-4B (width 2560, "
                    "32 layers, vocabulary 248320). For 2B or 9B use --head-backend torch "
                    "or auto without --batched."
                )
    if (
        not torch.cuda.is_available()
        or torch.version.hip is not None
        or not torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        raise ValueError(
            "SGLang LinearSpec needs an NVIDIA GPU with native BF16. "
            "See docs/reference.md for CPU text generation."
        )
    return "torch"


def main() -> None:
    p = parser()
    args = p.parse_args()
    # Spawned workers can open the config throughout the lifetime of the server.
    with ExitStack() as stack:
        try:
            if not args.dry_run and args.method == "linearspec" and args.stub is None:
                tmp = stack.enter_context(TemporaryDirectory(prefix="linear-spec-"))
                args.stub = Path(tmp) / "stub"
                prepare_stub(args.target, args.stub)
            argv, env = server_config(args, resolve_device=True)
            if args.dry_run:
                print(json.dumps({"args": argv, "environment": env}, indent=2))
                return
        except (ValueError, OSError, KeyError) as exc:
            p.error(str(exc))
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
