# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Install process-local worker hooks before SGLang binds imported classes."""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import os
import sys
from collections.abc import Callable
from types import ModuleType
from typing import Any

WORKER = "sglang.srt.speculative.dflash_worker_v2"
RUNNER = "sglang.srt.model_executor.model_runner"
GRAPH = "sglang.srt.model_executor.runner.decode_cuda_graph_runner"


def _patch(module: ModuleType) -> None:
    if os.environ["LINEAR_SPEC_METHOD"] == "linearspec":
        from . import sglang_gdn

        {
            WORKER: sglang_gdn.patch_module,
            RUNNER: sglang_gdn.patch_model_runner,
            GRAPH: sglang_gdn.patch_graph_runner,
        }[module.__name__](module)
    else:
        from .sglang_dflash_fused import install

        install()


class _Loader(importlib.abc.Loader):
    def __init__(self, original: Any, patch: Callable[[ModuleType], None]):
        self.original, self.patch = original, patch

    def create_module(self, spec: Any) -> Any:
        return self.original.create_module(spec)

    def exec_module(self, module: ModuleType) -> None:
        self.original.exec_module(module)
        self.patch(module)


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self, patches: dict[str, Callable[[ModuleType], None]]):
        self.patches = patches

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if fullname not in self.patches:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Missing SGLang 0.5.21 module: {fullname}")
        spec.loader = _Loader(spec.loader, self.patches[fullname])
        return spec


def install() -> None:
    method = os.environ["LINEAR_SPEC_METHOD"]
    patches = {}
    if method in ("linearspec", "dflash", "dspark"):
        patches[WORKER] = _patch
    if method == "linearspec":
        patches[RUNNER] = patches[GRAPH] = _patch
    if os.environ.get("LINEAR_SPEC_MULTIMODAL") == "1" and method != "plain":
        from .multimodal import _PATCHES

        patches.update(_PATCHES)
    if not patches or any(isinstance(f, _Finder) for f in sys.meta_path):
        return
    early = patches.keys() & sys.modules.keys()
    if early:
        raise RuntimeError(
            f"Install the LinearSpec overlay before importing {sorted(early)}"
        )
    sys.meta_path.insert(0, _Finder(patches))
