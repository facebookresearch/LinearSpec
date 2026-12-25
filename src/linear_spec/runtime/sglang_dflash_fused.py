# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Fused DFlash and DSpark draft forwards in the unmodified DFLASH verification loop."""

from __future__ import annotations

import logging
import os
from functools import partial
from types import SimpleNamespace
from typing import Any

import torch
from torch import Tensor

logger = logging.getLogger(__name__)
NCTX = 256


def _batch_limit() -> int:
    if os.environ.get("LINEAR_SPEC_BATCHED") == "1":
        try:
            limit = int(os.environ["LINEAR_SPEC_BATCH_MAX"])
        except (KeyError, ValueError):
            limit = 0
        if limit not in (2, 4, 8, 16, 32):
            raise ValueError("LINEAR_SPEC_BATCH_MAX must be 2, 4, 8, 16 or 32")
        if os.environ.get("LINEAR_SPEC_MULTIMODAL", "0") not in ("0", "1"):
            raise ValueError("LINEAR_SPEC_MULTIMODAL must be 0 or 1")
        if os.environ.get("LINEAR_SPEC_MROPE", "0") != "0":
            raise ValueError("Batched DFlash and DSpark drafts require 1-D positions")
        return limit
    return 1


class DFlashFusedRuntime:
    def __init__(self, worker: Any) -> None:
        from sglang.srt.speculative import dflash_worker_v2 as w

        from .fast_paged_dflash import FastPagedDFlash

        if worker.use_compact_draft_cache:
            raise NotImplementedError("fused DFlash: non-compact draft cache only")
        if float(worker._noise_embed_scale) != 1.0:
            raise NotImplementedError("fused DFlash: noise embedding scale 1")
        self.worker = worker
        self.device = torch.device(worker.device)
        runner = worker.model_runner
        target = runner.model
        vocab = int(runner.model_config.vocab_size)
        self.vocab = vocab
        embed = worker._full_embed_gpu
        if embed is None:
            embed = w.unwrap_lora_layer(
                w._resolve_dflash_embedding_module(worker.draft_model, target)
            ).weight
        lm_w = w.unwrap_lora_layer(target.lm_head).weight[:vocab]
        model = worker.draft_model
        self.block = int(model.block_size)
        self.head = os.environ.get("LINEAR_SPEC_DFLASH_HEAD", "full")
        self.max_b = _batch_limit()
        self.batched_mm = (
            self.max_b > 1 and os.environ.get("LINEAR_SPEC_MULTIMODAL") == "1"
        )
        self._logged_multi_request = False
        if self.max_b > 1 and self.head not in ("full", "dspark"):
            raise NotImplementedError("batched drafts require the full or DSpark head")
        self.fast = FastPagedDFlash(model, embed[:vocab], lm_w)
        if self.batched_mm:
            self._check_mm_runner(runner)
        self.layer_ids = [lay.layer_id for lay in self.fast.fd.layers]
        cap = max(int(getattr(runner, "max_running_requests", 0) or 0), 256)
        self.sampler = SimpleNamespace(
            out=torch.zeros(
                cap * (self.block - 1), dtype=torch.int64, device=self.device
            )
        )
        self._id_ring: Tensor | None = None
        self.batch: Any = None
        self.graph: Any = None
        self.g_ready = False
        if self.block != 16 or worker.block_size != self.block:
            raise ValueError("fused DFlash requires a 16-token block")
        if self.head == "dspark":
            from .sglang_dspark_fused import DSparkChain

            self.chain = DSparkChain(
                os.environ["LINEAR_SPEC_DSPARK_CKPT"], self.device, vocab
            )
        logger.info(
            "LinearSpec fused DFlash: %d layers (causal %s, windows %s), head %s",
            len(self.layer_ids),
            [lay.causal for lay in self.fast.fd.layers],
            [lay.window for lay in self.fast.fd.layers],
            self.head,
        )

    def _check_mm_runner(self, runner: Any) -> None:
        """Check the loaded projections as well as the launcher's config."""
        args = runner.server_args
        if args.tp_size != 1 or args.attention_backend != "flashinfer":
            raise ValueError(
                "Batched multimodal drafting requires single-GPU FlashInfer"
            )
        # ModelRunner's pool-derived limit is not set during worker construction.
        limit = getattr(args, "max_running_requests", None) or getattr(
            runner, "max_running_requests", None
        )
        if limit is not None and limit > self.max_b:
            raise ValueError("max_running_requests exceeds LINEAR_SPEC_BATCH_MAX")
        fd = self.fast.fd
        if (
            (self.vocab, len(fd.layers), fd.heads, fd.kv_heads, fd.head_dim)
            != (248320, 6, 32, 8, 128)
            or fd.embed.shape != (self.vocab, 2560)
            or fd.lm_w.shape != fd.embed.shape
            or any(layer.down_w.shape != (2560, 9216) for layer in fd.layers)
        ):
            raise ValueError("Expected the six-layer Qwen3.5-4B DFlash or DSpark draft")

    @property
    def req_to_token(self) -> Tensor:
        return self.worker.model_runner.req_to_token_pool.req_to_token

    @property
    def id_ring(self) -> Tensor:
        if self._id_ring is None:
            slots = int(self.worker.model_runner.req_to_token_pool.size) + 1
            self._id_ring = torch.zeros(
                slots, NCTX, dtype=torch.int32, device=self.device
            )
        return self._id_ring

    def pools(self) -> tuple[list[Tensor], list[Tensor]]:
        kv = self.worker.draft_model_runner.token_to_kv_pool
        return (
            [kv.get_key_buffer(i) for i in self.layer_ids],
            [kv.get_value_buffer(i) for i in self.layer_ids],
        )

    # -- the last NCTX committed ids per request (DSpark candidates)

    @torch.inference_mode()
    def append_ids(
        self, positions: Tensor, commit_lens: Tensor | None, extend_lens: Tensor | None
    ) -> None:
        req = self.batch.req_pool_indices.to(torch.long)
        if commit_lens is not None:
            if self.batched_mm and commit_lens.shape != req.shape:
                raise ValueError("Expected one committed length per DSpark request")
            bs = int(commit_lens.shape[0])
            tokens = self.worker._draft_block_tokens_buf[:bs].to(torch.int32)
            ids = torch.cat([self.id_ring[req], tokens], dim=1)
            at = commit_lens.to(torch.long)[:, None] + torch.arange(
                NCTX, device=ids.device
            )
            self.id_ring[req] = ids.gather(1, at)
            return
        assert extend_lens is not None
        lengths = extend_lens.tolist()
        slots = req.tolist()
        if self.batched_mm and (
            req.ndim != 1
            or extend_lens.shape != req.shape
            or len(set(slots)) != len(slots)
            or any(not 0 <= r < self.id_ring.shape[0] for r in slots)
            or any(n < 0 for n in lengths)
            or sum(lengths) != self.batch.input_ids.numel()
            or positions.numel() < sum(lengths)
        ):
            raise ValueError("Invalid DSpark prefill rows or lengths")
        off = 0
        for i, n in enumerate(lengths):
            if n <= 0:
                continue
            slot = slots[i]
            # Filter before narrowing: a large media placeholder can wrap to
            # a valid vocabulary id in int32. Never modify the target prompt.
            tokens = self.batch.input_ids[off : off + n]
            tokens = torch.where((tokens >= 0) & (tokens < self.vocab), tokens, 0).to(
                torch.int32
            )
            if int(positions[off]) == 0:
                self.id_ring[slot].fill_(int(tokens[0]))
            ids = torch.cat([self.id_ring[slot], tokens[-NCTX:]])
            self.id_ring[slot] = ids[-NCTX:]
            off += n

    # -- the draft step

    def build(self) -> None:
        dev, c = self.device, self.block
        self.g_ids = torch.zeros(c, dtype=torch.long, device=dev)
        self.g_req = torch.zeros(1, dtype=torch.long, device=dev)
        self.g_t = torch.ones(1, dtype=torch.int32, device=dev)
        self.g_loc = torch.zeros(
            self.req_to_token.shape[1], dtype=torch.int32, device=dev
        )
        self.g_arange = torch.arange(c, dtype=torch.long, device=dev)
        self.g_pos = torch.zeros(c, dtype=torch.long, device=dev)
        self.g_out = torch.zeros(c - 1, dtype=torch.long, device=dev)
        self.g_ctx = torch.zeros(NCTX, dtype=torch.int32, device=dev)
        if self.max_b > 1:
            self._build_b()
        self.g_ready = True

    def _build_b(self) -> None:
        # Allocate after the worker sizes its KV pools. Both paths share weights.
        from .fast_paged_dflash_b import FastPagedDFlashB

        dev, c, mb = self.device, self.block, self.max_b
        self.fast_b = FastPagedDFlashB(self.fast, mb)
        if self.head == "dspark":
            from .fast_dspark_batched import VanillaChainB

            self.chain_b = VanillaChainB(
                self.chain.w1, self.chain.w2, c, mb, n_ctx=NCTX, device=dev
            )
        self.b_ids = torch.zeros(mb, c, dtype=torch.long, device=dev)
        self.b_req = torch.zeros(mb, dtype=torch.long, device=dev)
        self.b_t = torch.ones(mb, dtype=torch.int32, device=dev)
        self.b_pos = torch.zeros(mb, c, dtype=torch.long, device=dev)
        self.b_out = torch.zeros(mb, c - 1, dtype=torch.long, device=dev)
        self.graphs_b: dict[int, Any] = {}

    def step_b(self, bs: int) -> None:
        ids, req = self.b_ids[:bs], self.b_req[:bs]
        lengths, pos = self.b_t[:bs], self.b_pos[:bs]
        # The two baseline drafts use 1-D positions, also for multimodal inputs.
        torch.add(self.g_arange[None, :], lengths[:, None], out=pos)
        kp, vp = self.pools()
        x, pending = self.fast_b.trunk(
            ids.reshape(-1), pos.reshape(-1), kp, vp, self.req_to_token, req, lengths
        )
        _, logits, drafts = self.fast_b.head(x, pending)
        if self.head == "dspark":
            ring = self.id_ring.index_select(0, req)
            ctx = torch.cat([ring[:, 1:], ids[:, :1].to(torch.int32)], dim=1)
            self.chain_b.setup(logits.view(bs, self.block, -1), ctx)
            tokens = self.chain_b.chain(ids[:, 0])
        else:
            tokens = drafts.view(bs, self.block)
        self.b_out[:bs].copy_(tokens[:, 1:])

    def step(self) -> None:
        self.g_loc.copy_(self.req_to_token.index_select(0, self.g_req)[0])
        if self.head == "dspark":
            ring = self.id_ring.index_select(0, self.g_req)[0]
            torch.cat([ring[1:], self.g_ids[:1].to(torch.int32)], out=self.g_ctx)
        torch.add(self.g_arange, self.g_t, out=self.g_pos)
        kp, vp = self.pools()
        if self.head == "dspark":
            x, pending = self.fast.trunk(
                self.g_ids, self.g_pos, kp, vp, self.g_loc, self.g_t
            )
            _, logits, _ = self.fast.fd.head_stage(x, pending)
            self.g_out.copy_(self.chain(logits, self.g_ctx, self.g_ids[:1]))
            return
        self.g_out.copy_(
            self.fast(self.g_ids, self.g_pos, kp, vp, self.g_loc, self.g_t)
        )

    def _capture_graph(self, bs: int, pool: Any = None) -> torch.cuda.CUDAGraph:
        step = self.step if bs == 1 else partial(self.step_b, bs)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.inference_mode():
            for _ in range(3 if bs == 1 else 2):
                step()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph, pool=pool):
            step()
        torch.cuda.synchronize()
        return graph

    @torch.inference_mode()
    def capture(self) -> None:
        if not self.g_ready:
            self.build()
        self.graph = self._capture_graph(1)
        logger.info("LinearSpec fused DFlash: captured the batch-1 draft graph")
        if self.max_b > 1:
            # Only one graph runs at a time. Outputs live outside the shared pool.
            pool = torch.cuda.graph_pool_handle()
            self.b_ids.zero_()
            self.b_req.zero_()
            self.b_t.fill_(1)
            for bs in range(self.max_b, 1, -1):
                self.graphs_b[bs] = self._capture_graph(bs, pool)
            logger.info(
                "Captured fused %s draft graphs for B=2..%d", self.head, self.max_b
            )

    def _check_mm_inputs(self, req: Tensor, lengths: Tensor, ids: Tensor) -> None:
        # Draft blocks contain a bonus token and masks, never vision placeholders.
        # Check before narrowing lengths or doing unchecked embedding/page reads.
        table = self.req_to_token
        for x in (req, lengths, ids):
            if x.dtype not in (torch.int32, torch.int64) or x.device != table.device:
                raise ValueError(
                    "Expected integer draft inputs on the request table device"
                )
        valid = (
            (req >= 0)
            & (req < table.shape[0])
            & (lengths > 0)
            & (lengths <= table.shape[1] - self.block)
            & ((ids >= 0) & (ids < self.vocab)).all(dim=1)
        )
        torch._assert_async(valid.all(), "Invalid fused draft row, length or token id")

    @torch.inference_mode()
    def draft(self, forward_batch: Any) -> Any:
        bs, c = int(forward_batch.batch_size), self.block
        if self.max_b > 1 and not 1 <= bs <= self.max_b:
            raise ValueError(
                f"Fused draft batch size {bs} outside 1..{self.max_b}; "
                "check LINEAR_SPEC_BATCH_MAX"
            )
        req, lengths = forward_batch.req_pool_indices, forward_batch.seq_lens
        if self.max_b > 1 and (req.shape != (bs,) or lengths.shape != (bs,)):
            raise ValueError("Expected one request index and sequence length per draft")
        if not self.g_ready:
            self.build()
        out = self.sampler.out[: bs * (c - 1)].view(bs, c - 1)
        ids = forward_batch.input_ids.view(bs, c)
        if self.batched_mm:
            self._check_mm_inputs(req, lengths, ids)
        if self.max_b == 1 or bs == 1:
            # Without opt-in, retain the original per-request forward even if
            # the server schedules concurrent requests.
            if bs > 1 and not self._logged_multi_request:
                logger.info(
                    "LinearSpec fused %s: serial batch-one replay for B=%d (--batched disabled)",
                    "DSpark" if self.head == "dspark" else "DFlash",
                    bs,
                )
                self._logged_multi_request = True
            for i in range(bs):
                self.g_ids.copy_(ids[i])
                self.g_req.copy_(req[i : i + 1])
                self.g_t.copy_(lengths[i : i + 1])
                if self.graph is not None:
                    self.graph.replay()
                else:
                    self.step()
                out[i].copy_(self.g_out)
        else:
            self.b_ids[:bs].copy_(ids)
            self.b_req[:bs].copy_(req)
            self.b_t[:bs].copy_(lengths)
            if self.graph is not None:
                self.graphs_b[bs].replay()
            else:
                self.step_b(bs)
            out.copy_(self.b_out[:bs])
            if not self._logged_multi_request:
                logger.info(
                    "LinearSpec fused %s: first batched draft B=%d cap=%d mode=%s",
                    "DSpark" if self.head == "dspark" else "DFlash",
                    bs,
                    self.max_b,
                    "cuda_graph" if self.graph is not None else "eager",
                )
                self._logged_multi_request = True
        return SimpleNamespace(
            logits_output=SimpleNamespace(hidden_states=None), can_run_graph=True
        )


def install() -> None:
    from sglang.srt.speculative import dflash_worker_v2 as w

    cls = w.DFlashWorkerV2
    init, generate = cls.__init__, cls.forward_batch_generation
    append, graphs = cls._append_target_hidden_to_draft_kv_by_loc, cls.init_cuda_graphs

    def active(self: Any) -> DFlashFusedRuntime | None:
        return getattr(self, "_lsf", None)

    def patched_init(self: Any, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        self._lsf = None
        if any(getattr(self, a, None) for a in ("selector", "lilicorr", "_is_domino")):
            raise NotImplementedError("fused DFlash: plain greedy DFLASH only")
        rt = DFlashFusedRuntime(self)
        self._lsf = rt
        self._draft_sampler = rt.sampler
        self.draft_model_runner.forward = rt.draft

    def patched_generate(self: Any, batch: Any, *args: Any, **kwargs: Any) -> Any:
        rt = active(self)
        if rt is not None:
            rt.batch = batch
            if (
                rt.batched_mm
                and rt.head == "dspark"
                and not batch.forward_mode.is_idle()
                and (batch.forward_mode.is_extend() or batch.is_extend_in_batch)
            ):
                # The append hook runs *after* target prefill. Keep the original
                # ids even if the vision embedding path clamps them in place.
                rt.batch = SimpleNamespace(
                    req_pool_indices=batch.req_pool_indices,
                    input_ids=batch.input_ids.clone(),
                )
        return generate(self, batch, *args, **kwargs)

    def patched_append(self: Any, **kwargs: Any) -> None:
        append(self, **kwargs)
        rt = active(self)
        th = kwargs.get("target_hidden")
        if rt is None or rt.head != "dspark" or th is None or th.numel() == 0:
            return
        rt.append_ids(
            kwargs["positions"], kwargs.get("commit_lens"), kwargs.get("extend_lens")
        )

    def patched_graphs(self: Any) -> None:
        rt = active(self)
        if rt is None:
            graphs(self)
            return
        # the stock draft forward never runs; our step captures its own graph
        self._draft_worker.init_cuda_graphs(capture_decode_cuda_graph=False)
        self._draft_sampler = rt.sampler
        enabled = (
            w.get_exec().graph.cuda_graph_config.decode.backend != w.Backend.DISABLED
        )
        if enabled:
            rt.capture()

    cls.__init__ = patched_init
    cls.forward_batch_generation = patched_generate
    cls._append_target_hidden_to_draft_kv_by_loc = patched_append
    cls.init_cuda_graphs = patched_graphs
