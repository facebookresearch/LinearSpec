# (c) Meta Platforms, Inc. and affiliates.
# Portions adapted from SGLang 0.5.21 (Apache License, Version 2.0).
# Copyright 2023-2024 SGLang Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Copyright (c) Meta Platforms, Inc. and affiliates.

"""LinearSpec worker for SGLang 0.5.21.

``LinearSpecGDNWorker.forward_batch_generation`` adapts the DFlashWorkerV2
loop in sglang/srt/speculative/dflash_worker_v2.py, in particular the target
verification and acceptance/commit section marked below. These portions
are separately licensed under Apache-2.0. The draft step reads the target's
committed recurrent and convolution states and paged KV directly, with no
auxiliary hidden-state capture or draft KV append.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

if TYPE_CHECKING:
    from .sglang_gdnb import BatchedGDNDrafter

logger = logging.getLogger(__name__)

BLOCK = 16
BUCKETS = (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144)


class SGLangGDNDrafter:
    """The tconv drafter on SGLang's pools. Static device scalars (``t32`` =
    committed length T, ``anchor``, ``ridx`` = req pool row, ``midx`` = mamba
    slot) are refilled before each replay; ``out [15]`` holds the drafts."""

    mdelta: Tensor | None = None
    _mdelta_host = 0
    tok_hist: Tensor | None = None
    ptr_loop: Any = None
    batched: BatchedGDNDrafter | None = None
    batch_max = 0
    # Only a live paired ablation needs independent recurrent/conv indices.
    conv_midx: Tensor | None = None

    def __init__(self, ckpt: str, max_context: int) -> None:
        from . import sglang_gdn_kernels as pk
        from .fast_pass import LiftPass
        from .checkpoints import load_draft, load_subset

        self.pk = pk
        backend = os.environ.get("LINEAR_SPEC_HEAD_BACKEND", "persistent")
        if backend not in ("persistent", "torch"):
            raise ValueError("Resolve the head backend with linear_spec.runtime.serve")
        self.torch_head = backend == "torch"
        self.max_context = max_context
        if os.environ.get("LINEAR_SPEC_BATCHED") == "1":
            from .sglang_gdnb import batch_limit

            self.batch_max = batch_limit(max_context, backend)
        logger.info("LinearSpec pointer head: %s", backend)
        self.model = model = load_draft(ckpt, os.environ["LINEAR_SPEC_TARGET"]).cuda()
        self.fast = LiftPass(model)
        cfg = model.config
        self.gdn_layers = [m for kind, m, _ in self.fast.top if kind == "gdn"]
        self.attn_layers = [m for kind, m, _ in self.fast.top if kind == "attn"]
        self.markov_layer = cfg.markov_state_layer
        if (
            len(self.gdn_layers) != 3
            or len(self.attn_layers) != 1
            or self.markov_layer not in self.gdn_layers
        ):
            raise ValueError(
                "expected three GDN copies, a final attention copy, and a GDN head"
            )
        if getattr(model.markov, "pointer", None) is None:
            raise ValueError(
                "the serving checkpoint must include a trained bigram pointer"
            )
        self.subset = load_subset(
            os.environ["LINEAR_SPEC_TOKEN_RANK"], model.markov.bias.weight.shape[0]
        )
        self.conv_layers = sorted(set(self.gdn_layers) | set(self.fast.conv))
        if max_context + BLOCK > BUCKETS[-1]:
            raise ValueError("Context too long for the available graph buckets")
        self.buckets = [b for b in BUCKETS if b < max_context + BLOCK]
        self.buckets.append(next(b for b in BUCKETS if b >= max_context + BLOCK))
        dev = "cuda"
        self.t32 = torch.zeros(1, device=dev, dtype=torch.int32)
        self.anchor = torch.zeros(1, device=dev, dtype=torch.long)
        self.ridx = torch.zeros(1, device=dev, dtype=torch.long)
        self.midx = torch.zeros(1, device=dev, dtype=torch.long)
        self.pos = torch.zeros(BLOCK, device=dev, dtype=torch.long)
        self.arange = torch.arange(BLOCK, device=dev)
        self.mrope = os.environ.get("LINEAR_SPEC_MROPE") == "1"
        self.mdelta = torch.zeros(1, device=dev, dtype=torch.long)
        self._mdelta_host = 0
        self.out = torch.zeros(BLOCK - 1, device=dev, dtype=torch.long)
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}

        logger.info(
            "LinearSpec: GDN %s, attention %s, lift KV %s",
            self.gdn_layers,
            self.attn_layers,
            self.fast.kv,
        )

    def attach(self, model_runner: Any) -> None:
        if self.batched is not None:
            raise RuntimeError("Cannot rebind a batched drafter to different pools")
        if self.batch_max:
            from .sglang_gdnb import check_runner

            check_runner(self, model_runner)
        r2t_pool = model_runner.req_to_token_pool
        kv_pool = model_runner.token_to_kv_pool
        mp = r2t_pool.mamba_pool
        cache = mp.mamba_cache
        self.r2t_pool = r2t_pool
        temporal = cache.temporal
        conv = cache.conv[0]
        if len(cache.conv) != 1:
            raise NotImplementedError("one conv state tensor per GDN layer expected")
        self.src_state: dict[int, Tensor] = {}
        self.src_conv: dict[int, Tensor] = {}
        conv_layers = self.conv_layers or self.gdn_layers
        for m in self.gdn_layers:
            self.src_state[m] = temporal[r2t_pool.mamba_map[m]]  # [slots, HV, V, K]
        for m in conv_layers:
            self.src_conv[m] = conv[r2t_pool.mamba_map[m]]  # [slots, conv_dim, 3]
        hv, v_dim, k_dim = temporal.shape[-3:]
        conv_dim, win = conv.shape[-2:]
        if win != 3 or temporal.dtype != torch.float32:
            raise NotImplementedError(f"conv window {win}, ssm dtype {temporal.dtype}")
        dev = temporal.device
        self.state = {
            m: torch.zeros(1, hv, k_dim, v_dim, device=dev, dtype=torch.float32)
            for m in self.gdn_layers
        }
        self.hist = {
            m: torch.zeros(1, win, conv_dim, device=dev, dtype=conv.dtype)
            for m in conv_layers
        }
        r2t = r2t_pool.req_to_token
        self.paged_by_layer = {
            m: self.pk.PagedKV(
                kv_pool.get_key_buffer(m), kv_pool.get_value_buffer(m), r2t, self.ridx
            )
            for m in self.attn_layers
        }
        for kind, m, g in self.fast.top:
            if kind == "attn":
                g.paged = self.paged_by_layer[m]
        a = self.attn_layers[-1]
        self.paged = self.paged_by_layer[a]
        k_buf = self.paged.k
        self.fast.paged = self.paged
        self.r2t_flat, self.r2t_w = r2t.view(-1), int(r2t.shape[1])
        if self.ptr_loop is None:
            self.tok_hist = torch.zeros(
                r2t.shape[0], r2t.shape[1] + 2 * BLOCK, device=dev, dtype=torch.int32
            )
            if self.batch_max:
                # The batched preflight rejects gaps in a committed prefix.
                self.tok_hist.fill_(-1)
            self.ar17 = torch.arange(BLOCK + 1, device=dev)
            layer = int(self.model.config.markov_pointer_layer)
            vbuf = kv_pool.get_value_buffer(layer)
            buffers = (self.tok_hist, self.ridx, self.t32, r2t, vbuf)
            if self.torch_head:
                from .torch_head import TorchPointerLoop

                self.ptr_loop = TorchPointerLoop(
                    self.model.markov, self.subset, *buffers
                )
            else:
                from .fast_markov_ptr import FastMarkovSmemPtrLoop

                self.ptr_loop = FastMarkovSmemPtrLoop(
                    self.model.markov, self.subset, self.model.markov.pointer, *buffers
                )
        fast = self.fast
        self.lift_kv = {
            m: (kv_pool.get_key_buffer(m), kv_pool.get_value_buffer(m)) for m in fast.kv
        }
        self.inv_freq = next(g for kind, _, g in fast.top if kind == "attn").inv_freq
        if self.batch_max:
            from .sglang_gdnb import BatchedGDNDrafter

            self.batched = BatchedGDNDrafter(self, self.batch_max)
        logger.info(
            "LinearSpec GDN drafter: entry lift, K/V rows of layers %s at T - 1 from the "
            "KV pool (un-rotated over %d dims), conv rows of layers %s",
            list(fast.kv),
            2 * self.inv_freq.shape[0],
            list(fast.conv),
        )
        logger.info(
            "LinearSpec GDN drafter attached: ssm %s %s, conv %s %s, L%d KV %s, req_to_token %s",
            tuple(temporal.shape),
            temporal.dtype,
            tuple(conv.shape),
            conv.dtype,
            a,
            tuple(k_buf.shape),
            tuple(r2t.shape),
        )

    def gather(self) -> None:
        t = self.t32.long() + self.mdelta if self.mrope else self.t32.long()
        self.pos.copy_(t + self.arange)
        for m in self.gdn_layers:
            st = self.src_state[m].index_select(0, self.midx)  # [1, HV, V, K]
            self.state[m].copy_(st.transpose(-1, -2))
        conv_slot = self.midx if self.conv_midx is None else self.conv_midx
        for m in self.hist:
            cv = self.src_conv[m].index_select(0, conv_slot)  # [1, conv_dim, 3]
            self.hist[m].copy_(cv.transpose(1, 2))

    def lift_rows(self) -> Tensor:
        """The lift's block-row inputs ``[C, H]`` (after ``gather``)."""
        fast = self.fast
        prev = (self.t32.long() - 1).clamp(min=0)
        loc = self.r2t_flat.index_select(0, self.ridx * self.r2t_w + prev).long()
        parts = []
        for m in fast.kv:
            kb, vb = self.lift_kv[m]
            k = kb.index_select(0, loc)[0].float()  # [Hkv, D], post-RoPE
            v = vb.index_select(0, loc)[0].float()
            k = unrope(k, prev + self.mdelta if self.mrope else prev, self.inv_freq)
            parts += [k.reshape(1, -1), v.reshape(1, -1)]
        conv_last = {m: self.hist[m][0, -1] for m in fast.conv}
        return fast.lift_kv(self.anchor, parts, conv_last)

    def body(self, bucket: int):
        from .fast_pass import pointer_split

        chunk, nsplit = pointer_split(bucket)
        fast = self.fast

        def fn() -> None:
            self.gather()
            fast.dev = (self.t32, chunk, nsplit)
            kv = {m: (None, None) for m in self.attn_layers}
            hidden, logits, _ = fast(
                self.lift_rows(),
                self.state,
                self.hist,
                kv,
                self.pos,
                argmax=not self.torch_head,
            )
            inputs = (hidden, logits, self.anchor, self.state[self.markov_layer])
            if self.torch_head:
                proposals = self.ptr_loop(*inputs, bucket=bucket)
            else:
                proposals = self.ptr_loop(*inputs)
            self.out.copy_(proposals[0])

        return fn

    def bucket(self, t_upper: int) -> int:
        for b in self.buckets:
            if t_upper + BLOCK <= b:
                return b
        raise ValueError(
            f"context {t_upper} beyond the largest bucket {self.buckets[-1]}"
        )

    @torch.inference_mode()
    def capture(self, graphs: bool = True) -> None:
        t0 = time.perf_counter()
        pool = torch.cuda.graph_pool_handle()
        self.t32.fill_(1)  # The first bigram requires a nonempty prefix.
        for b in self.buckets:
            fn = self.body(b)
            with (
                self.batched.warmup_single()
                if self.batched is not None
                else nullcontext()
            ):
                fn()
                if not graphs:
                    continue
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    for _ in range(2):
                        fn()
                torch.cuda.current_stream().wait_stream(side)
                torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                fn()
            torch.cuda.synchronize()
            self.graphs[b] = g
        if self.batched is not None:
            self.batched.capture(graphs=graphs)
        logger.info(
            "LinearSpec GDN drafter: %d graphs (buckets %s) in %.1f s",
            len(self.graphs),
            self.buckets,
            time.perf_counter() - t0,
        )

    @torch.inference_mode()
    def run(self, t_upper: int) -> None:
        b = self.bucket(t_upper)
        g = self.graphs.get(b)
        if g is not None:
            g.replay()
        else:
            self.body(b)()

    def write_prompt(self, batch: Any) -> None:
        """Token history: an extend batch's ids at ``[prefix, prefix + extend)``."""
        ids = batch.input_ids
        # Media placeholders may be outside the vocabulary. Only vocabulary
        # ids can be used as successors to index the embedding / logit tables.
        ids = torch.where((ids >= 0) & (ids < self.ptr_loop.vocab), ids, 0)
        rows = (
            batch.req_pool_indices_cpu
            if getattr(batch, "req_pool_indices_cpu", None) is not None
            else batch.req_pool_indices
        ).tolist()
        if self.batch_max and (
            len(set(rows)) != len(rows)
            or len(rows) != len(batch.prefix_lens)
            or len(rows) != len(batch.extend_lens)
            or sum(batch.extend_lens) != ids.numel()
        ):
            raise ValueError("Invalid LinearSpec prefill rows or lengths")
        off = 0
        for r, p, n in zip(rows, batch.prefix_lens, batch.extend_lens):
            if self.batch_max:
                if not (
                    0 <= r < self.tok_hist.shape[0] and 0 <= p <= p + n <= self.r2t_w
                ):
                    raise ValueError("LinearSpec prefill exceeds the request table")
                if p == 0:
                    # A reused request row must not inherit an old prompt.
                    self.tok_hist[r].fill_(-1)
            self.tok_hist[r, p : p + n].copy_(ids[off : off + n])
            off += n

    def write_block(
        self,
        req_pool_indices: Tensor,
        prefix_lens: Tensor,
        anchors: Tensor,
        out_tokens: Tensor,
    ) -> None:
        """Token history after a verify: the anchor at T, the committed block
        ``out_tokens [bs, 16]`` (accepted drafts, then the bonus) at T + 1 ...;
        the rows past the commit are overwritten before they are read."""
        w = self.tok_hist.shape[1]
        ar = self.ar17[: out_tokens.shape[1] + 1]
        pos = (prefix_lens.view(-1, 1).long() + ar).clamp(max=w - 1)
        flat = req_pool_indices.view(-1, 1).long() * w + pos
        vals = torch.cat([anchors.view(-1, 1).long(), out_tokens.long()], 1)
        self.tok_hist.view(-1).index_copy_(
            0, flat.view(-1), vals.view(-1).to(torch.int32)
        )

    def draft(
        self,
        prefix_lens: Tensor,
        bonus: Tensor,
        req_pool_indices: Tensor,
        mamba_indices: Tensor,
        t_upper: list[int],
        out: Tensor,
        deltas: list[int] | None = None,
        *,
        swap_recurrent: bool = False,
    ) -> None:
        """Drafts for each request into ``out [bs, 15]``; ``deltas``: the
        requests' M-RoPE position deltas (``LINEAR_SPEC_MROPE=1``; None = all 0)."""
        if swap_recurrent and (
            self.batch_max
            or self.conv_midx is None
            or out.shape[0] != 2
            or mamba_indices.numel() != 2
        ):
            raise ValueError("A recurrent swap requires two paired serial replays")
        if self.batch_max:
            if self.batched is None:
                raise RuntimeError(
                    "Attach the batched LinearSpec drafter before decoding"
                )
            self.batched.draft(
                prefix_lens,
                bonus,
                req_pool_indices,
                mamba_indices,
                t_upper,
                out,
                deltas,
            )
            return
        for i in range(out.shape[0]):
            j = 1 - i if swap_recurrent else i
            if self.conv_midx is not None:
                self.conv_midx.copy_(mamba_indices[i : i + 1])
            self._draft_single(
                prefix_lens[i : i + 1],
                bonus[i : i + 1],
                req_pool_indices[i : i + 1],
                mamba_indices[j : j + 1],
                t_upper[i],
                out[i],
                deltas[i] if deltas is not None else 0,
            )

    def check_decode_rows(self, rows: Tensor, lengths: Tensor) -> None:
        """Validate live row addresses before the scheduler's unchecked gather."""
        if (
            rows.shape != lengths.shape
            or rows.ndim != 1
            or not 1 <= rows.numel() <= self.batch_max
            or rows.dtype not in (torch.int32, torch.int64)
            or lengths.dtype not in (torch.int32, torch.int64)
            or rows.device != self.tok_hist.device
            or lengths.device != self.tok_hist.device
        ):
            raise ValueError("Expected one request row and length per live draft")
        # Enqueue on the decode stream, before either request-table lookup.
        # These are engine invariants, not recoverable per-request errors.
        in_range = (
            (rows >= 0)
            & (rows < self.tok_hist.shape[0])
            & (lengths > 0)
            & (lengths <= self.r2t_w - BLOCK)
            & (lengths <= self.max_context)
        )
        torch._assert_async(
            in_range.all(), "Invalid batched decode row or reservation length"
        )

    def _draft_single(
        self,
        prefix: Tensor,
        bonus: Tensor,
        ridx: Tensor,
        midx: Tensor,
        upper: int,
        out: Tensor,
        delta: int,
    ) -> None:
        self.t32.copy_(prefix)
        self.anchor.copy_(bonus)
        self.ridx.copy_(ridx)
        self.midx.copy_(midx)
        self.set_delta(delta)
        self.run(upper)
        out.copy_(self.out[: out.shape[0]])

    def set_delta(self, d: int) -> None:
        """Refill the device delta only when it changes (no per-cycle launch at batch 1)."""
        if d != self._mdelta_host:
            self.mdelta.fill_(d)
            self._mdelta_host = d


def unrope(k: Tensor, pos: Tensor, inv_freq: Tensor) -> Tensor:
    """Pre-RoPE keys from post-RoPE ones ``k [..., D]`` (fp32) at position ``pos``
    ``[1]``: the inverse of rotate_half over the first ``2 * len(inv_freq)`` dims
    (the convention of the target's text RoPE and of ``fast_kernels._rope_norm``)."""
    half = inv_freq.shape[0]
    freq = pos.to(torch.float32) * inv_freq  # [half]
    c, s = freq.cos(), freq.sin()
    y1, y2 = k[..., :half], k[..., half : 2 * half]
    return torch.cat([y1 * c + y2 * s, y2 * c - y1 * s, k[..., 2 * half :]], -1)


def _media_delta(media: Any) -> int | None:
    t = getattr(media, "mrope_position_delta", None)
    return int(t.reshape(-1)[0]) if t is not None else None


def request_deltas(
    batch: Any, cache: dict[Any, int]
) -> tuple[list[int], dict[Any, int]]:
    """Prefer explicit offsets, including zero. Only fall back to the request's
    cached offset when its media metadata is absent on this step."""
    mm = batch.multimodal_inputs or [None] * len(batch.reqs)
    seen, out = {}, []
    for req, m in zip(batch.reqs, mm, strict=True):
        d = _media_delta(m)
        media = getattr(req, "multimodal_inputs", None)
        if d is None:
            d = _media_delta(media)
        if d is None:
            if (m is not None or media is not None) and req.rid not in cache:
                raise ValueError("Missing M-RoPE offset for an image request")
            d = cache.get(req.rid, 0)
        seen[req.rid] = d
        out.append(d)
    return out, seen


def _make_worker_class(base: type) -> type:
    from sglang.srt.speculative import dflash_worker_v2 as w

    from . import memory_policy

    efficient = memory_policy.enabled()
    if efficient:
        base = memory_policy.target_only(base, w.mambaish_config)

    class LinearSpecGDNWorker(base):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            if self.block_size != BLOCK:
                raise NotImplementedError(
                    f"block size {self.block_size} (drafter: {BLOCK})"
                )
            if self.use_compact_draft_cache:
                raise NotImplementedError("draft window / compact cache not supported")
            ckpt = os.environ["LINEAR_SPEC_GDN_CKPT"]
            max_ctx = int(self.model_runner.model_config.context_len)
            self._ls = SGLangGDNDrafter(ckpt, max_ctx)
            if efficient:
                memory_policy.apply(self)
            self._ls_deltas: dict[Any, int] = {}
            self._pairs = None
            if path := os.environ.get("LINEAR_SPEC_PAIR_PLAN"):
                from .live_pairs import LivePairs

                if self._ls.batch_max or self._ls.mrope:
                    raise ValueError(
                        "Paired state swaps use single-request text replays"
                    )
                self._pairs = LivePairs(Path(path))
                self._ls.conv_midx = torch.zeros_like(self._ls.midx)

        def init_cuda_graphs(self) -> None:
            super().init_cuda_graphs()
            self._ls.attach(self.model_runner)
            graphs = (
                w.get_exec().graph.cuda_graph_config.decode.backend
                != w.Backend.DISABLED
            )
            # Thousands of small PyTorch ops per bucket would otherwise inflate
            # the CUDA graph pool. Target verification graphs remain enabled.
            self._ls.capture(graphs=graphs and not self._ls.torch_head)

        def _prefill_mrope_deltas(self, batch: Any) -> None:
            # Extend batches can omit live requests. Update only their own rows,
            # and never inherit an old offset on a new zero-prefix prefill.
            mm = batch.multimodal_inputs or [None] * len(batch.reqs)
            for req, prefix, media in zip(
                batch.reqs, batch.prefix_lens, mm, strict=True
            ):
                delta = _media_delta(media)
                if delta is not None:
                    self._ls_deltas[req.rid] = delta
                elif prefix == 0:
                    self._ls_deltas.pop(req.rid, None)

        def _mrope_deltas(self, batch: Any) -> list[int]:
            out, self._ls_deltas = request_deltas(batch, self._ls_deltas)
            # Verification must see the same request-local offsets, including
            # cached values if this decode step no longer carries image data.
            batch._linear_spec_offsets = tuple(out)
            return out

        def forward_batch_generation(
            self,
            batch: Any,
            on_publish: Any = None,
            grammar_barrier: Any = None,
            pp_proxy_tensors: Any = None,
        ) -> Any:
            self._validate_phase1_sampling_support(batch)
            if not hasattr(self._ls, "paged"):
                self._ls.attach(self.model_runner)
            if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
                # Target prefill only: no aux hidden capture, no draft KV.
                if not batch.forward_mode.is_idle():
                    if self._ls.mrope:
                        self._prefill_mrope_deltas(batch)
                    self._ls.write_prompt(batch)
                batch_output = self.target_worker.forward_batch_generation(
                    batch,
                    pp_proxy_tensors=pp_proxy_tensors,
                    capture_hidden_mode=w.CaptureHiddenMode.NULL,
                )
                next_token_ids = batch_output.next_token_ids
                new_seq_lens = batch.seq_lens
                batch_output.new_seq_lens = new_seq_lens
                if on_publish is not None:
                    on_publish(batch_output.new_seq_lens)
                if batch.forward_mode.is_idle():
                    batch_output.next_draft_input = (
                        w.DFlashDraftInputV2.create_idle_input(device=self.device)
                    )
                    return batch_output
                if batch_output.logits_output is not None:
                    batch_output.logits_output.hidden_states = None
                batch_output.next_draft_input = self._make_next_draft_input_prefill(
                    bonus_tokens=next_token_ids, seq_lens=new_seq_lens
                )
                return batch_output

            if batch.spec_info is None:
                batch.spec_info = w.DFlashDraftInputV2.create_idle_input(
                    device=self.device
                )
            draft_input = batch.spec_info
            if batch.forward_mode.is_idle():
                empty_ids = torch.empty((0,), dtype=torch.int64, device=self.device)
                empty_lens = torch.empty((0,), dtype=torch.int32, device=self.device)
                nxt = self._make_next_draft_input_decode(
                    bonus_tokens=torch.empty(
                        (0,), device=self.device, dtype=torch.int64
                    ),
                    new_seq_lens=torch.empty(
                        (0,), device=self.device, dtype=torch.int64
                    ),
                )
                if on_publish is not None:
                    on_publish(nxt.new_seq_lens)
                return w.GenerationBatchResult(
                    logits_output=None,
                    next_token_ids=empty_ids,
                    accept_lens=empty_lens,
                    next_draft_input=nxt,
                    can_run_cuda_graph=False,
                    speculative_num_draft_tokens=int(self.block_size),
                    new_seq_lens=nxt.new_seq_lens,
                )

            batch.seq_lens.record_stream(torch.cuda.current_stream())
            bs = len(batch.seq_lens)
            block_size = int(self.block_size)
            if self._ls.batch_max:
                self._ls.check_decode_rows(batch.req_pool_indices, batch.seq_lens)
            self._ensure_draft_block_buffers(bs)
            block_ids = self._draft_block_ids_buf[:bs]
            prefix_lens = batch.seq_lens
            positions_2d = self._draft_block_positions_buf[:bs]
            verify_out_cache_loc_2d = self._draft_verify_out_cache_loc_buf[:bs]
            w._prepare_dflash_draft_block_unchecked(
                bonus_tokens=draft_input.bonus_tokens.view(-1),
                prefix_lens=prefix_lens.view(-1),
                req_pool_indices=batch.req_pool_indices.view(-1),
                req_to_token=self.model_runner.req_to_token_pool.req_to_token,
                block_ids_out=block_ids,
                positions_out=positions_2d,
                cache_loc_out=verify_out_cache_loc_2d,
                mask_token_id=int(self._mask_token_id),
            )
            positions = positions_2d.reshape(-1)
            verify_out_cache_loc = verify_out_cache_loc_2d.reshape(-1)

            # Draft into the reserved verification block.
            if batch.seq_lens_cpu is not None:
                t_upper = batch.seq_lens_cpu.tolist()
            elif draft_input.nxt_kv_lens_cpu is not None:
                t_upper = draft_input.nxt_kv_lens_cpu.tolist()
            else:
                t_upper = prefix_lens.tolist()
            draft_tokens = self._draft_block_tokens_buf[:bs]
            draft_tokens[:, 0].copy_(block_ids[:, 0])
            mamba_indices = self.model_runner.req_to_token_pool.get_mamba_indices(
                batch.req_pool_indices
            )
            swap = self._pairs is not None and self._pairs.select(batch.reqs)
            self._ls.draft(
                prefix_lens,
                block_ids[:, 0],
                batch.req_pool_indices,
                mamba_indices,
                t_upper,
                draft_tokens[:, 1:],
                deltas=self._mrope_deltas(batch) if self._ls.mrope else None,
                swap_recurrent=swap,
            )
            if self._pairs is not None:
                self._pairs.record(batch.reqs, swap)

            grammar_tree = (
                w.GrammarTree.from_linear_chain(draft_tokens)
                if batch.has_grammar
                else None
            )
            # SGLang 0.5.21, dflash_worker_v2.py: target verification,
            # logit adjustments, acceptance, and recurrent-state commit.
            verify_input = w.DFlashVerifyInput(
                draft_token=draft_tokens.reshape(-1),
                positions=positions,
                draft_token_num=block_size,
                custom_mask=None,
                capture_hidden_mode=w.CaptureHiddenMode.NULL,
            )
            batch.out_cache_loc = verify_out_cache_loc
            sampling_info = batch.sampling_info
            seq_lens_pre_verify = (
                batch.seq_lens.clone() if self._need_mamba_verify_commit else None
            )
            seq_lens_cpu_backup = batch.seq_lens_cpu
            seq_lens_sum_backup = batch.seq_lens_sum
            if seq_lens_cpu_backup is not None:
                verify_host_seq_lens = seq_lens_cpu_backup + block_size
                batch.seq_lens_cpu = verify_host_seq_lens
                batch.seq_lens_sum = int(verify_host_seq_lens.sum())
            elif draft_input.nxt_kv_lens_cpu is not None:
                batch.seq_lens_cpu = draft_input.nxt_kv_lens_cpu
                batch.seq_lens_sum = int(draft_input.nxt_kv_lens_sum)
            verify_forward_batch, _ = verify_input.prepare_for_verify(
                batch, self.target_worker
            )
            batch.seq_lens_cpu = seq_lens_cpu_backup
            batch.seq_lens_sum = seq_lens_sum_backup
            target_out = self.target_worker.forward_batch_generation(
                batch=None,
                forward_batch=verify_forward_batch,
                is_verify=True,
                skip_attn_backend_init=True,
            )
            logits_output = target_out.logits_output
            can_run_cuda_graph = target_out.can_run_cuda_graph

            grammar_mask = None
            if batch.has_grammar:
                grammar_mask = w.build_grammar_vocab_mask(
                    reqs=batch.reqs,
                    tree=grammar_tree,
                    sampling_info=batch.sampling_info,
                    device=logits_output.next_token_logits.device,
                    barrier=grammar_barrier,
                )
            if sampling_info is not None:
                w.apply_dflash_verify_logits_adjustments(
                    next_token_logits=logits_output.next_token_logits,
                    sampling_info=sampling_info,
                    draft_token_num=block_size,
                )
            if grammar_mask is not None:
                grammar_mask.apply(logits_output.next_token_logits)

            accept_len, commit_lens, bonus, out_tokens, new_seq_lens, _ = (
                self._accept_block(
                    candidates=draft_tokens,
                    next_token_logits=logits_output.next_token_logits,
                    sampling_info=sampling_info,
                    draft_input=draft_input,
                    prefix_lens=prefix_lens,
                    bs=bs,
                )
            )
            if self._ls.tok_hist is not None:
                self._ls.write_block(
                    batch.req_pool_indices, prefix_lens, block_ids[:, 0], out_tokens
                )
            if batch.return_logprob:
                w.compute_spec_logprobs(
                    batch,
                    logits_output,
                    out_tokens.reshape(-1),
                    chain_stride=block_size,
                )
            if self._need_mamba_verify_commit:
                if new_seq_lens is None:
                    new_seq_lens = prefix_lens + commit_lens.to(prefix_lens.dtype)
                self._update_target_mamba_state_after_verify(
                    batch=batch,
                    seq_lens_pre_verify=seq_lens_pre_verify,
                    seq_lens_post_verify=new_seq_lens,
                    commit_lens=commit_lens,
                )
            if new_seq_lens is None:
                new_seq_lens = prefix_lens + commit_lens.to(prefix_lens.dtype)
            if on_publish is not None:
                on_publish(new_seq_lens)
            logits_output.hidden_states = None
            next_draft_input = self._make_next_draft_input_decode(
                bonus_tokens=bonus, new_seq_lens=new_seq_lens
            )
            return w.GenerationBatchResult(
                logits_output=logits_output,
                next_token_ids=out_tokens.reshape(-1),
                accept_lens=commit_lens,
                can_run_cuda_graph=can_run_cuda_graph,
                next_draft_input=next_draft_input,
                speculative_num_draft_tokens=block_size,
                new_seq_lens=new_seq_lens,
                routed_experts_output=target_out.routed_experts_output,
                indexer_topk_output=target_out.indexer_topk_output,
            )

    LinearSpecGDNWorker.__name__ = "LinearSpecGDNWorker"
    return LinearSpecGDNWorker


def patch_model_runner(mod: Any) -> None:
    """``ModelRunner``: our drafter reads no target hidden states, so the DFLASH
    target captures none (no aux layers; the stock stub's ``target_layer_ids``
    are dropped)."""
    mr = mod.ModelRunner
    if getattr(mr, "_linear_spec_nocap", False):
        return
    orig = mr.init_spec_aux_hidden_state

    def init_spec_aux_hidden_state(self: Any) -> None:
        orig(self)
        if self.spec_algorithm.is_dflash_family() and not self.is_draft_worker:
            self.spec_aux_config.dflash_use_aux_hidden_state = False
            self.spec_aux_config.dflash_target_layer_ids = None
            logger.info("LinearSpec GDN: target aux hidden-state capture off")

    mr.init_spec_aux_hidden_state = init_spec_aux_hidden_state
    mr._linear_spec_nocap = True


def patch_graph_runner(mod: Any) -> None:
    """``DecodeCudaGraphRunner``: the target's DFLASH verify graphs are captured
    with ``CaptureHiddenMode.NULL`` (stock: FULL, for the draft-KV append)."""
    from sglang.srt.model_executor.forward_batch_info import (
        CaptureHiddenMode,
    )

    gr = mod.DecodeCudaGraphRunner
    if getattr(gr, "_linear_spec_nocap", False):
        return
    orig = gr.get_spec_info

    def get_spec_info(self: Any, num_tokens: int) -> Any:
        spec_info = orig(self, num_tokens)
        m = self.model_runner
        if (
            spec_info is not None
            and m.spec_algorithm.is_dflash_family()
            and not m.is_draft_worker
        ):
            spec_info.capture_hidden_mode = CaptureHiddenMode.NULL
        return spec_info

    gr.get_spec_info = get_spec_info
    gr._linear_spec_nocap = True


def patch_module(mod: Any) -> None:
    """Replace ``mod.DFlashWorkerV2`` (the stock DFLASH worker module) with
    our subclass."""
    if getattr(mod, "_linear_spec_gdn", False):
        return
    mod._linear_spec_stock_worker = mod.DFlashWorkerV2
    mod.DFlashWorkerV2 = _make_worker_class(mod.DFlashWorkerV2)
    mod._linear_spec_gdn = True
    logger.info("LinearSpec GDN worker installed over DFlashWorkerV2")
