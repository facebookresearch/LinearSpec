# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Sweep prepared local JSONL workloads on sequential, single-GPU servers."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from functools import partial
from itertools import product
from pathlib import Path
from typing import NamedTuple

from ..data._io import fresh_output, json_rows
from . import benchmark
from .sweep_report import Job, Reference, Row, summarize, write_json, write_tables

FUSED = ("linearspec", "dflash", "dspark")
METHODS = ("plain", *FUSED, "stock-dflash")
LOOPBACK = "127.0.0.1"


class Workload(NamedTuple):
    task: str
    length: str
    path: Path


def _workload(value: str) -> Workload:
    parts = value.split(":", 2)
    if (
        len(parts) != 3
        or not parts[2]
        or not all(
            re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", s) for s in parts[:2]
        )
    ):
        raise argparse.ArgumentTypeError("Expected TASK:LENGTH:FILE with simple labels")
    return Workload(parts[0], parts[1], Path(parts[2]))


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument(
        "--workload",
        action="append",
        required=True,
        type=_workload,
        metavar="TASK:LENGTH:FILE",
        help="JSONL with rendered text or prompt-only input_ids, not conversations. "
        "Repeat for each labeled workload.",
    )
    p.add_argument(
        "--output", type=Path, required=True, help="New directory outside the checkout"
    )
    p.add_argument("--target", type=Path, required=True)
    p.add_argument(
        "--methods", choices=METHODS, nargs="+", default=["plain", "linearspec"]
    )
    p.add_argument("--baseline", choices=METHODS, default="plain")
    p.add_argument("--draft", type=Path, help="Local LinearSpec draft")
    p.add_argument("--token-rank", type=Path)
    p.add_argument("--stub", type=Path)
    p.add_argument(
        "--memory-efficient",
        action="store_true",
        help="Pass --memory-efficient only to LinearSpec",
    )
    p.add_argument(
        "--head-backend", choices=("auto", "persistent", "torch"), default="auto"
    )
    p.add_argument(
        "--dflash-draft", type=Path, help="Converted dflash / stock-dflash directory"
    )
    p.add_argument("--dspark-draft", type=Path, help="Converted dspark directory")
    p.add_argument(
        "--context-lengths",
        type=int,
        nargs="+",
        default=[40960],
        help="Server limits, in tokens",
    )
    p.add_argument("--concurrency", type=int, nargs="+", default=[1])
    p.add_argument(
        "--min-running-requests",
        type=int,
        default=1,
        help="Server limit is max(this, client concurrency)",
    )
    p.add_argument("--mem-fraction-static", type=float, default=0.75)
    p.add_argument("--multimodal", action="store_true")
    p.add_argument(
        "--batched",
        action="store_true",
        help="Enable supported fused kernels at server limits above one",
    )
    p.add_argument(
        "--port",
        type=int,
        default=0,
        help="Loopback port (0: select a fresh port per server)",
    )
    p.add_argument(
        "--startup-timeout", type=int, default=900, help="Seconds per server"
    )
    p.add_argument("--runs", type=int, default=1)
    p.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="First-prompt repeats before each timed run",
    )
    p.add_argument(
        "--max-new",
        type=int,
        default=4096,
        help="Default and upper bound; never silently truncate a row's cap",
    )
    p.add_argument(
        "--synthetic", action="store_true", help="Label the input sets as synthetic"
    )
    p.add_argument(
        "--require-parity",
        action="store_true",
        help="Exit 1 after reporting greedy differences",
    )
    p.add_argument(
        "--plan-only",
        action="store_true",
        help="Check workload and matrix only; no weights, network or subprocesses",
    )
    return p


def _validate(a: argparse.Namespace) -> None:
    for axis in (
        a.methods,
        a.concurrency,
        a.context_lengths,
        [(w.task, w.length) for w in a.workload],
    ):
        if len(axis) != len(set(axis)):
            raise ValueError(
                "Repeated methods, contexts, concurrency or task/length labels"
            )
    if a.baseline not in a.methods:
        raise ValueError("Include --baseline in --methods")
    if a.require_parity and len(a.methods) < 2:
        raise ValueError("--require-parity needs a baseline and a second method")
    if not all(16 < n <= 262144 - 16 for n in a.context_lengths):
        raise ValueError("Invalid server context length")
    if (
        min(*a.concurrency, a.min_running_requests, a.runs, a.startup_timeout) < 1
        or a.warmup < 0
        or a.max_new < 2
        or not 0 <= a.port <= 65535
        or not 0 < a.mem_fraction_static < 1
    ):
        raise ValueError(
            "Invalid concurrency, runs, timeout, warmup, cap, port or memory fraction"
        )
    if a.batched and (
        not set(FUSED).intersection(a.methods)
        or not 2 <= max(*a.concurrency, a.min_running_requests) <= 32
        or max(a.context_lengths) > 141312
        or a.head_backend == "torch"
    ):
        raise ValueError(
            "--batched requires fused 4B, limit 2–32, context <= 141312 and no torch head"
        )
    if "linearspec" in a.methods:
        if not a.draft or not a.token_rank:
            raise ValueError("LinearSpec needs --draft and --token-rank")
    elif (
        a.draft
        or a.token_rank
        or a.stub
        or a.memory_efficient
        or a.head_backend != "auto"
    ):
        raise ValueError(
            "Only LinearSpec takes --draft, --token-rank, --stub, --memory-efficient or --head-backend"
        )
    if bool(a.dflash_draft) != bool({"dflash", "stock-dflash"}.intersection(a.methods)):
        raise ValueError(
            "Use --dflash-draft exactly when running dflash or stock-dflash"
        )
    if bool(a.dspark_draft) != ("dspark" in a.methods):
        raise ValueError("Use --dspark-draft exactly when running dspark")
    if not a.plan_only:
        for path in (a.target, a.draft, a.dflash_draft, a.dspark_draft, a.stub):
            if path and not (path / "config.json").is_file():
                raise ValueError(
                    f"Expected a local model directory with config.json: {path}"
                )
        if a.token_rank and not a.token_rank.is_file():
            raise ValueError("Expected a local --token-rank file")


def _load(w: Workload, a: argparse.Namespace) -> tuple[Row, list[Job]]:
    seen, fingerprints = set(), set()
    caps, lengths, jobs = [], [], []
    digest = hashlib.sha256()
    for i, row in enumerate(json_rows([w.path])):
        key = row.get("id", i)
        if type(key) not in (str, int) or not str(key).strip() or str(key) in seen:
            raise ValueError("Expected unique, nonempty string or integer request ids")
        seen.add(str(key))
        # Only the standalone benchmark client accepts a tokenizer. Keep the
        # sweep's plan and live runs on the same pre-rendered inputs.
        if "conversations" in row or ("text" in row) == ("input_ids" in row):
            hint = (
                " Render conversations with the target chat template first and use "
                "eval-requests.jsonl (docs/training_walkthrough.md, step 10)."
                if "conversations" in row
                else " See docs/sweep.md for the JSONL format."
            )
            raise ValueError(
                f"{w.task}:{w.length} request {i + 1}: sweep requires exactly one "
                f"of rendered text or prompt-only input_ids.{hint}"
            )
        body = benchmark.request_body(row, a.max_new)
        if body.get("image_data") and not a.multimodal:
            raise ValueError("Inline images require --multimodal")
        cap = body["sampling_params"]["max_new_tokens"]
        if cap < 2 or row.get("max_new", cap) > a.max_new:
            raise ValueError(
                "Each max_new must be between 2 and --max-new; refusing to clip"
            )
        length = len(body.get("input_ids", []))
        if max(1, length) + cap > min(a.context_lengths):
            raise ValueError(
                "Input plus generation cap exceeds the smallest server context"
            )
        caps.append(cap)
        if length:
            lengths.append(length)
        fingerprint = benchmark.request_fingerprint(body)
        if fingerprint in fingerprints:
            raise ValueError("Duplicate rendered request; use --runs to repeat")
        fingerprints.add(fingerprint)
        digest.update(json.dumps([str(key), fingerprint]).encode() + b"\n")
        jobs.append((str(i), body))
    if len(jobs) < max(a.concurrency):
        raise ValueError(
            "Each workload needs at least as many distinct requests as peak concurrency"
        )
    return {
        "task": w.task,
        "length": w.length,
        "requests_per_run": len(jobs),
        "workload_sha256": digest.hexdigest(),
        "max_new_min": min(caps),
        "max_new_max": max(caps),
        "known_input_lengths": len(lengths),
        "known_min": min(lengths, default=None),
        "known_max": max(lengths, default=None),
    }, jobs


def plan(a: argparse.Namespace) -> Row:
    _validate(a)
    methods = [a.baseline, *(m for m in a.methods if m != a.baseline)]
    launches = []
    for context, c, method in product(a.context_lengths, a.concurrency, methods):
        limit = max(a.min_running_requests, c)
        launches.append(
            {
                "context_length": context,
                "concurrency": c,
                "max_running_requests": limit,
                "method": method,
                "batched": a.batched and limit > 1 and method in FUSED,
            }
        )
    return {
        "mode": "plan-only" if a.plan_only else "measured",
        "input_type": "synthetic" if a.synthetic else "user-provided",
        "baseline": a.baseline,
        "runs": a.runs,
        "warmup": a.warmup,
        "max_new": a.max_new,
        "mem_fraction_static": a.mem_fraction_static,
        "multimodal": a.multimodal,
        "head_backend_requested": a.head_backend if "linearspec" in methods else None,
        "explicit_stub": bool(a.stub),
        "linearspec_memory_efficient": a.memory_efficient,
        "port": a.port or "auto",
        "startup_timeout_s": a.startup_timeout,
        "workloads": [_load(w, a)[0] for w in a.workload],
        "launches": launches,
        "cells": len(launches) * len(a.workload),
    }


def _argv(a: argparse.Namespace, launch: Row, port: int) -> list[str]:
    method = launch["method"]
    argv = [
        sys.executable,
        "-m",
        "linear_spec.runtime.serve",
        "--method",
        method,
        "--target",
        str(a.target.resolve()),
        "--port",
        str(port),
        "--context-length",
        str(launch["context_length"]),
        "--max-running-requests",
        str(launch["max_running_requests"]),
        "--mem-fraction-static",
        str(a.mem_fraction_static),
    ]
    if method == "linearspec":
        argv += [
            "--draft",
            str(a.draft.resolve()),
            "--token-rank",
            str(a.token_rank.resolve()),
            "--head-backend",
            a.head_backend,
        ]
        if a.stub:
            argv += ["--stub", str(a.stub.resolve())]
        if a.memory_efficient:
            argv.append("--memory-efficient")
        # Only the dedicated local paired experiment supplies this private plan.
        if "pair_plan" in launch:
            argv += ["--pair-plan", str(launch["pair_plan"])]
    elif method != "plain":
        draft = a.dspark_draft if method == "dspark" else a.dflash_draft
        argv += ["--draft", str(draft.resolve())]
    if launch["batched"]:
        argv.append("--batched")
    if a.multimodal:
        argv.append("--multimodal")
    return argv


def _exited(pid: int) -> bool:
    # Keep the session leader unreaped until the final group signal: its PID
    # (and hence our isolated process group id) cannot be recycled underneath us.
    return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None


def _listener(pid: int, port: int) -> str | None:
    """Return the new launcher's listening socket inode, never a stale server's."""
    if _exited(pid):
        raise RuntimeError("Server exited; see launcher stderr")
    proc = Path("/proc") / str(pid)
    address = f"0100007F:{port:04X}"
    with (proc / "net/tcp").open() as sockets:
        for line in sockets:
            fields = line.split()
            if fields[1] == address and fields[3] == "0A":  # TCP_LISTEN
                inode = fields[9]
                for fd in (proc / "fd").iterdir():
                    with suppress(FileNotFoundError):  # unrelated fd closed
                        if os.readlink(fd) == f"socket:[{inode}]":
                            return inode
                raise RuntimeError("Loopback listener is not owned by the new server")
    return None


def _health(pid: int, port: int, timeout: float) -> str:
    inode = _listener(pid, port)
    if not inode:
        raise RuntimeError("Launcher reported ready without a loopback listener")
    conn = http.client.HTTPConnection(LOOPBACK, port, timeout=timeout)
    try:
        conn.request("GET", "/health")
        with conn.getresponse() as response:
            if response.status != 200 or _listener(pid, port) != inode:
                raise RuntimeError("New server failed its loopback health check")
        return inode
    finally:
        conn.close()


def _stop(proc: subprocess.Popen, exited: threading.Thread) -> None:
    try:
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        if exited.ident is not None:
            exited.join(timeout=15)
    finally:
        # Also cover a failed launcher that left workers in its process group.
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        if exited.ident is not None:
            exited.join()
        proc.wait()


@contextmanager
def _server(a: argparse.Namespace, launch: Row) -> Iterator[tuple[int, int, str]]:
    if not sys.platform.startswith("linux") or not Path("/proc/self/net/tcp").is_file():
        raise RuntimeError(
            "Live sweeps require Linux procfs to verify listener ownership"
        )
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((LOOPBACK, a.port))
        port = sock.getsockname()[1]
    # Releasing the port for SGLang is not an ownership guarantee. Check the
    # actual listener before sending even a health check, then fence each run.
    wake = threading.Event()
    ready = False

    def stream_logs() -> None:
        nonlocal ready
        try:
            with proc.stdout as stream:
                for line in stream:
                    print(line, end="", file=sys.stderr, flush=True)
                    if "server is fired up and ready" in line.lower():
                        ready = True
                        wake.set()
        finally:
            wake.set()  # EOF before readiness is a startup failure.

    def wait_for_exit() -> None:
        # Workers may still hold the pipe open after a launcher failure.
        os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)
        wake.set()

    logs = threading.Thread(target=stream_logs, daemon=True)
    exited = threading.Thread(target=wait_for_exit, daemon=True)
    proc = subprocess.Popen(
        _argv(a, launch, port),
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        env={
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONUNBUFFERED": "1",
        },
    )
    try:
        deadline = time.monotonic() + a.startup_timeout
        logs.start()
        exited.start()
        if not wake.wait(a.startup_timeout) or time.monotonic() >= deadline:
            raise TimeoutError(
                "Local server did not become ready before --startup-timeout"
            )
        if not ready:
            raise RuntimeError("Launcher exited before the SGLang readiness message")
        inode = _health(proc.pid, port, min(10, deadline - time.monotonic()))
        yield proc.pid, port, inode
    finally:
        _stop(proc, exited)
        if logs.ident is not None:
            logs.join(timeout=5)


def _measure(
    pool: ThreadPoolExecutor, server: tuple[int, int, str], jobs: list[Job], warmup: int
) -> tuple[list[Row], float]:
    pid, port, inode = server
    if _listener(pid, port) != inode:
        raise RuntimeError("Server listener changed before measurement")
    generate = partial(benchmark.generate, port=port, keep=True)
    for _ in range(warmup):
        generate(jobs[0])
    start = time.perf_counter()
    rows = list(pool.map(generate, jobs))
    wall = time.perf_counter() - start
    if _listener(pid, port) != inode:
        raise RuntimeError("Server listener changed during measurement")
    return rows, wall


def execute(a: argparse.Namespace, manifest: Row) -> list[Row]:
    rows = []
    references: dict[Workload, Reference] = {}
    for launch in manifest["launches"]:
        if launch["method"] == a.baseline:
            references.clear()
        print(f"Launching {launch}", file=sys.stderr, flush=True)
        # On interruption stop the server before waiting for client threads.
        with (
            ThreadPoolExecutor(max_workers=launch["concurrency"]) as pool,
            _server(a, launch) as server,
        ):
            for workload, expected in zip(
                a.workload, manifest["workloads"], strict=True
            ):
                info, jobs = _load(workload, a)
                if info != expected:
                    raise ValueError("Workload changed since preflight")
                cell = {
                    **launch,
                    "task": workload.task,
                    "length": workload.length,
                    "input_type": manifest["input_type"],
                    "baseline": a.baseline,
                    "runs": a.runs,
                }
                samples = [
                    _measure(pool, server, jobs, a.warmup) for _ in range(a.runs)
                ]
                result = summarize(cell, jobs, samples, references.get(workload))
                if launch["method"] == a.baseline:
                    references[workload] = result
                rows.append(result.summary)
                del samples, jobs
    return rows


def _terminate(*_args: object) -> None:
    raise SystemExit(128 + signal.SIGTERM)


def main(argv: Sequence[str] | None = None) -> None:
    p = parser()
    a = p.parse_args(argv)
    differences = 0
    try:
        with fresh_output(a.output) as staged:
            manifest = plan(a)
            staged.mkdir(mode=0o700)
            if not a.plan_only:
                previous = signal.signal(signal.SIGTERM, _terminate)
                try:
                    rows = execute(a, manifest)
                finally:
                    signal.signal(signal.SIGTERM, previous)
                write_tables(staged, rows)
                differences = sum(r["different"] or 0 for r in rows)
                manifest["parity_differences"] = differences
            write_json(staged / "manifest.json", manifest)
    except (
        OSError,
        ValueError,
        ArithmeticError,
        RuntimeError,
        http.client.HTTPException,
    ) as exc:
        p.error(str(exc))
    print(
        json.dumps(
            {
                "mode": manifest["mode"],
                "cells": manifest["cells"],
                "output": str(a.output),
            }
        )
    )
    if differences:
        print(
            f"{differences} mismatched request pairs; affected ratios withheld",
            file=sys.stderr,
        )
        if a.require_parity:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
