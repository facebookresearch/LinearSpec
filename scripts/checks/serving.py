# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Offline installation gate: dependencies, device, SGLang hooks and real loader.

Run in a fresh serving environment, from the checkout. No package installation,
model files, server, network calls or changes to the installed worker source.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def probe() -> None:
    """Test the exact overlay entry points and a small BF16 CUDA operation."""
    from importlib import import_module
    from importlib.metadata import version

    import torch
    from linear_spec.runtime import overlay

    if version("sglang").split("+")[0] != "0.5.21":
        raise RuntimeError("The worker API probe requires SGLang 0.5.21")
    os.environ.update(
        LINEAR_SPEC_METHOD="linearspec",
        LINEAR_SPEC_MULTIMODAL="0",
        LINEAR_SPEC_MROPE="0",
        LINEAR_SPEC_BATCHED="0",
        LINEAR_SPEC_MEMORY_EFFICIENT="0",
    )
    overlay.install()
    worker = import_module(overlay.WORKER)
    runner = import_module(overlay.RUNNER)
    graph = import_module(overlay.GRAPH)
    if not (
        getattr(worker, "_linear_spec_gdn", False)
        and getattr(runner.ModelRunner, "_linear_spec_nocap", False)
        and getattr(graph.DecodeCudaGraphRunner, "_linear_spec_nocap", False)
        and callable(getattr(worker, "_prepare_dflash_draft_block_unchecked", None))
        and hasattr(worker.DFlashWorkerV2, "_accept_block")
    ):
        raise RuntimeError("Incompatible serving worker API or incomplete hooks")
    x = torch.eye(32, dtype=torch.bfloat16, device="cuda")
    torch.testing.assert_close(x @ x, x, rtol=0, atol=0)
    torch.cuda.synchronize()


def check(mode: str) -> dict[str, bool]:
    # A module imported in the wrong order can mask an overlay failure. Use
    # fresh processes and the invoking interpreter, never a shell's pip.
    checks = {
        "dependencies": ["-m", "pip", "check"],
        "device_and_versions": ["-m", "linear_spec.doctor", mode],
        "worker_and_bf16": [str(Path(__file__).resolve()), "--worker-probe"],
        "draft_loader": [
            "-m",
            "unittest",
            "discover",
            "-s",
            "tests/runtime",
            "-p",
            "test_stub.py",
            "-k",
            "test_sglang_draft_loader",
            "-v",
        ],
    }
    results = {}
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
    )
    for name, command in checks.items():
        try:
            result = subprocess.run(
                [sys.executable, *command],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=180,
            )
        except subprocess.TimeoutExpired:
            print(f"{name}: timed out", file=sys.stderr)
            results[name] = False
            continue
        ok = result.returncode == 0
        if name == "draft_loader":
            ok = (
                ok
                and "Ran 1 test" in result.stderr
                and "skipped" not in result.stderr.lower()
            )
        results[name] = ok
        if not ok:
            print(
                f"{name}: {result.stdout[-2400:]}\n{result.stderr[-1400:]}",
                file=sys.stderr,
            )
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--head-backend", choices=("persistent", "torch"), default="persistent"
    )
    p.add_argument("--worker-probe", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker_probe:
        probe()
        return
    results = check("serve-torch" if args.head_backend == "torch" else "serve")
    print(json.dumps({"checks": results, "ok": all(results.values())}, indent=2))
    if not all(results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
