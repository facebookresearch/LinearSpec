# (c) Meta Platforms, Inc. and affiliates.

"""Fused DFlash and DSpark draft forwards in the unmodified DFLASH verification loop."""

from __future__ import annotations

import logging
import os
from types import SimpleNamespace
from typing import Any

import torch
from torch import Tensor

logger = logging.getLogger(__name__)
NCTX = 256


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
        self.fast = FastPagedDFlash(model, embed[:vocab], lm_w)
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
            bs = int(commit_lens.shape[0])
            tokens = self.worker._draft_block_tokens_buf[:bs].to(torch.int32)
            ids = torch.cat([self.id_ring[req], tokens], dim=1)
            at = commit_lens.to(torch.long)[:, None] + torch.arange(
                NCTX, device=ids.device
            )
            self.id_ring[req] = ids.gather(1, at)
            return
        assert extend_lens is not None
        off = 0
        for i, n in enumerate(extend_lens.tolist()):
            if n <= 0:
                continue
            slot = int(req[i])
            tokens = self.batch.input_ids[off : off + n].to(torch.int32)
            tokens = torch.where((tokens >= 0) & (tokens < self.vocab), tokens, 0)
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
        self.g_ready = True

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

    def capture(self) -> None:
        if not self.g_ready:
            self.build()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.inference_mode():
            for _ in range(3):
                self.step()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph):
            self.step()
        torch.cuda.synchronize()
        self.graph = graph
        logger.info("LinearSpec fused DFlash: captured the batch-1 draft graph")

    @torch.inference_mode()
    def draft(self, forward_batch: Any) -> Any:
        if not self.g_ready:
            self.build()
        bs, c = int(forward_batch.batch_size), self.block
        out = self.sampler.out[: bs * (c - 1)].view(bs, c - 1)
        ids = forward_batch.input_ids.view(bs, c)
        for i in range(bs):
            self.g_ids.copy_(ids[i])
            self.g_req.copy_(forward_batch.req_pool_indices[i : i + 1])
            self.g_t.copy_(forward_batch.seq_lens[i : i + 1])
            if self.graph is not None:
                self.graph.replay()
            else:
                self.step()
            out[i].copy_(self.g_out)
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
