# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Opt-in, startup-only memory policy for the LinearSpec worker on SGLang 0.5.21."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from importlib.metadata import version
from typing import Any

import torch
from torch import nn

from .prepare import STUB_MARKER

logger = logging.getLogger(__name__)


def enabled() -> bool:
    """Resolve once when building the worker class, including in spawned workers."""
    flag = os.environ.get("LINEAR_SPEC_MEMORY_EFFICIENT", "0")
    if flag == "0":
        return False
    if flag != "1":
        raise ValueError("LINEAR_SPEC_MEMORY_EFFICIENT must be 0 or 1")
    if os.environ.get("LINEAR_SPEC_METHOD") != "linearspec":
        raise ValueError("LINEAR_SPEC_MEMORY_EFFICIENT=1 requires --method linearspec")
    if version("sglang").split("+", 1)[0] != "0.5.21":
        raise RuntimeError("--memory-efficient requires sglang==0.5.21")
    return True


@torch.no_grad()
def _alias_vocab(drafter: Any, runner: Any) -> int:
    """Validate both roles before rebinding either. Return unique draft payload bytes."""
    model, fast = drafter.model, drafter.fast
    embedding = model.embed_tokens.weight
    head = model.verifier_lm_head.weight
    if fast.model is not model or fast.lm_w is not head:
        raise RuntimeError("Unexpected LinearSpec vocabulary references")
    if drafter.graphs or drafter.ptr_loop is not None or drafter.batched is not None:
        raise RuntimeError(
            "Alias the vocabulary before attaching or capturing the draft"
        )

    # The two Qwen weights can be tied or independent. Never choose a target
    # parameter by shape, and never change a target Parameter or its flags.
    target_embedding, target_head = runner.model.get_embed_and_head()
    shape = (runner.model_config.vocab_size, runner.model_config.hidden_size)
    for role, draft, target in (
        ("embedding", embedding, target_embedding),
        ("LM head", head, target_head),
    ):
        for weight in (draft, target):
            if (
                not isinstance(weight, torch.Tensor)
                or weight.dtype != torch.bfloat16
                or weight.layout != torch.strided
                or weight.shape != shape
                or not weight.is_contiguous()
                or weight.device != embedding.device
                or weight.is_meta
                or weight.data_ptr() % 16
            ):
                raise ValueError(
                    f"Expected a full, aligned, contiguous BF16 {role} on the draft device"
                )
        # Integer views distinguish signed zero. Compare in chunks so even a
        # materialized equality mask needs at most 16 MiB at width 4,096.
        for left, right in zip(
            draft.view(torch.int16).split(4096),
            target.view(torch.int16).split(4096),
            strict=True,
        ):
            if not torch.equal(left, right):
                raise ValueError(f"LinearSpec {role} differs from the loaded target")

    previous = {embedding.data_ptr(), head.data_ptr()}
    current = {target_embedding.data_ptr(), target_head.data_ptr()}
    shared_embedding = nn.Parameter(target_embedding.detach(), requires_grad=False)
    shared_head = (
        shared_embedding
        if len(current) == 1
        else nn.Parameter(target_head.detach(), requires_grad=False)
    )
    model.embed_tokens.weight = shared_embedding
    model.verifier_lm_head.weight = shared_head
    fast.lm_w = shared_head  # LiftPass caches this reference at construction.
    return len(previous - current) * embedding.nbytes


def apply(worker: Any) -> None:
    """Run at the end of worker construction, before the scheduler sizes target KV."""
    runner, stub = worker.model_runner, worker.draft_model_runner
    if (
        not getattr(type(worker), "_ls_target_only", False)
        or runner.is_draft_worker
        or not runner.spec_algorithm.is_dflash()
        or (runner.tp_size, runner.pp_size, runner.dp_size) != (1, 1, 1)
        or runner.startup_weight_load is not None
        or runner.lora_manager is not None
        or runner.model_config.quantization is not None
    ):
        raise RuntimeError(
            "Expected a fully loaded single-GPU LinearSpec target without LoRA or quantization"
        )
    if (
        not stub.is_draft_worker
        or stub.draft_load_format != "dummy"
        or getattr(stub.model_config.hf_config, STUB_MARKER, None) != "dflash-dummy-v1"
        or worker.use_compact_draft_cache
    ):
        raise RuntimeError(
            "--memory-efficient requires the LinearSpec dummy stub without windowing"
        )
    for model_runner in (runner, stub):
        if (
            model_runner.memory_pool_config is not None
            or model_runner.req_to_token_pool is not None
            or model_runner.token_to_kv_pool_allocator is not None
            or getattr(model_runner, "token_to_kv_pool", None) is not None
        ):
            raise RuntimeError("Memory policy must run before SGLang pool allocation")
    aux = runner.spec_aux_config
    if (
        aux.dflash_use_aux_hidden_state
        or aux.dflash_target_layer_ids is not None
        or aux.dflash_draft_num_layers != 1
    ):
        raise RuntimeError(
            "Expected the LinearSpec no-capture overlay and one stub layer"
        )
    cell_bytes = aux.dflash_draft_cell_size_per_token
    device = worker._ls.model.embed_tokens.weight.device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        before = torch.cuda.memory_allocated(device)
    payload = _alias_vocab(worker._ls, runner)
    delta = None
    if device.type == "cuda":
        # No old draft weight references survive the helper. Return cached
        # blocks before SGLang profiles available memory for the target pool.
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        delta = before - torch.cuda.memory_allocated(device)

    # SGLang can budget the unused runner either by layer count or by its
    # explicit bytes/token. Remove both, not the target's verify reservation.
    aux.dflash_draft_num_layers = 0
    aux.dflash_draft_cell_size_per_token = None
    worker._ls_vocab_ready = True
    logger.info(
        "LinearSpec memory policy: vocab_alias_bytes=%d cuda_allocated_drop_bytes=%s "
        "previous_stub_bytes_per_token=%s",
        payload,
        delta,
        cell_bytes,
    )


def target_only(base: type, mambaish_config: Callable[[Any], Any]) -> type:
    """Interpose only on stub setup, below LinearSpec's own graph and forward methods."""

    class TargetOnly(base):
        _ls_target_only = True
        _ls_vocab_ready = False
        _ls_pool_skipped = False

        def alloc_memory_pool(
            self,
            memory_pool_config=None,
            req_to_token_pool=None,
            token_to_kv_pool_allocator=None,
        ) -> None:
            runner = self.model_runner
            if (
                not self._ls_vocab_ready
                or memory_pool_config is None
                or req_to_token_pool is None
                or token_to_kv_pool_allocator is None
                or memory_pool_config is not runner.memory_pool_config
                or req_to_token_pool is not runner.req_to_token_pool
                or token_to_kv_pool_allocator is not runner.token_to_kv_pool_allocator
                or runner.spec_aux_config.dflash_draft_num_layers != 0
                or runner.spec_aux_config.dflash_draft_cell_size_per_token is not None
            ):
                raise RuntimeError("Unexpected LinearSpec target pool initialization")
            self._ls_pool_skipped = True

        def init_attention_backends(self) -> None:
            # Stock DFLASH also decides whether accepted steps must be committed
            # here. A GDN target without that callback is not safe to serve.
            runner = self.model_runner
            if (
                not self._ls_pool_skipped
                or mambaish_config(runner.model_config) is None
                or not callable(
                    getattr(
                        runner.attn_backend, "update_mamba_state_after_mtp_verify", None
                    )
                )
            ):
                raise RuntimeError(
                    "Missing LinearSpec target pool or GDN verify commit support"
                )
            self._need_mamba_verify_commit = True

        @property
        def spec_v2_attn_backends(self) -> tuple:
            return (self.model_runner.attn_backend,)

        def _draft_model_runners(self) -> tuple:
            # No sidecar for cache management or post-capture resizing.
            return ()

        @property
        def graph_memory_usage(self) -> dict:
            return dict(self._additional_graph_memory_usage)

        @property
        def graph_time_usage(self) -> dict:
            return dict(self._additional_graph_time_usage)

        def init_cuda_graphs(self) -> None:
            # LinearSpecGDNWorker attaches and captures its own drafter next.
            stub = self.draft_model_runner
            if not self._need_mamba_verify_commit or any(
                getattr(stub, field, None) is not None
                for field in (
                    "token_to_kv_pool",
                    "attn_backend",
                    "decode_cuda_graph_runner",
                    "prefill_cuda_graph_runner",
                )
            ):
                raise RuntimeError("Unexpected LinearSpec graph initialization")
            embedding, head = self.model_runner.model.get_embed_and_head()
            if (
                self._ls.model.embed_tokens.weight.data_ptr() != embedding.data_ptr()
                or self._ls.fast.lm_w.data_ptr() != head.data_ptr()
            ):
                raise RuntimeError("LinearSpec vocabulary alias lost before capture")
            logger.info(
                "LinearSpec memory policy active: stub_kv_pool=off stub_backend=off "
                "stub_graphs=off target_commit=on"
            )

    return TargetOnly
