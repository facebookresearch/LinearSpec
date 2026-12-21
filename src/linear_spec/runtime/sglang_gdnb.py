# Copyright (c) Meta Platforms, Inc. and affiliates.

"""One LinearSpec draft pass and one 15-step GDN head loop for a request batch.

The batch-one drafter owns the model, paged KV, history and Mamba views. Each
batch bucket has a graph but uses the same static inputs, workspace and output.
Like the worker, this object is for serial use on one GPU and one decode stream.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import Any, Iterator

import torch
import torch.nn.functional as F
from torch import Tensor

from .sglang_gdn import BLOCK, SGLangGDNDrafter

logger = logging.getLogger(__name__)

MAX_CONTEXT = 141312
BATCH_CAPS = (2, 4, 8, 16, 32)
# Preserve the small batches and matrix shapes used by the serving kernels.
BUCKETS = (2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32)


def batch_limit(max_context: int, backend: str) -> int:
    """Validate the opt-in worker configuration before allocating the model."""
    raw = os.environ.get("LINEAR_SPEC_BATCH_MAX")
    if raw not in {str(n) for n in BATCH_CAPS}:
        raise ValueError(f"LINEAR_SPEC_BATCH_MAX must be one of {BATCH_CAPS}")
    if backend != "persistent":
        raise ValueError("Batched LinearSpec requires the persistent SM80 head")
    if not BLOCK < max_context <= MAX_CONTEXT:
        raise ValueError(f"Batched LinearSpec context length must be 17..{MAX_CONTEXT}")
    mm = os.environ.get("LINEAR_SPEC_MULTIMODAL", "0")
    if mm not in ("0", "1") or os.environ.get("LINEAR_SPEC_MROPE", "0") != mm:
        raise ValueError(
            "Enable LINEAR_SPEC_MULTIMODAL and LINEAR_SPEC_MROPE together for "
            "batched LinearSpec, or disable both for text only"
        )
    return int(raw)


def check_runner(base: SGLangGDNDrafter, runner: Any) -> None:
    """Reject incompatible geometry before building either pointer extension."""
    if (getattr(runner, "max_running_requests", None) or 1) > base.batch_max:
        raise ValueError("max_running_requests exceeds LINEAR_SPEC_BATCH_MAX")
    args = getattr(runner, "server_args", None)
    if (
        getattr(args, "attention_backend", "flashinfer") != "flashinfer"
        or getattr(args, "tp_size", 1) != 1
    ):
        raise ValueError("Batched LinearSpec requires single-GPU FlashInfer serving")
    _check_model(base)
    props = torch.cuda.get_device_properties(base.fast.lm_w.device)
    if (props.major, props.minor, props.multi_processor_count) != (8, 0, 108):
        raise ValueError("Batched LinearSpec requires a full SM80 GPU (108 SMs)")


def _check_model(base: SGLangGDNDrafter) -> None:
    fast = base.fast
    if (
        base.torch_head
        or base.markov_layer != 30
        or fast.kv != [27, 31]
        or fast.conv != [28, 29, 30]
        or fast.lm_w.shape != (248320, 2560)
        or [(kind, m) for kind, m, _ in fast.top]
        != [("gdn", 28), ("gdn", 29), ("gdn", 30), ("attn", 31)]
    ):
        raise ValueError(
            "Batched LinearSpec requires the dense Qwen3.5-4B lift/pointer draft"
        )
    for _, _, g in fast.top[:3]:
        s = g.spec
        if (
            s.hidden_size,
            s.intermediate_size,
            s.num_k_heads,
            s.num_v_heads,
            s.head_k_dim,
            s.head_v_dim,
            s.conv_kernel,
        ) != (2560, 9216, 16, 32, 128, 128, 4):
            raise ValueError("Unexpected Qwen3.5-4B GDN geometry")
    h = fast.top[-1][2]
    if (
        h.heads,
        h.kv_heads,
        h.lag_heads,
        h.head_dim,
        h.lag_topk,
        h.inv_freq.numel(),
    ) != (16, 4, 4, 256, 8, 32):
        raise ValueError(
            "Expected causal 16-query/4-KV attention, four top-8 lag heads and 64 rotary dimensions"
        )
    if h.attn_down_w.shape != (2560, 9216):
        raise ValueError("Unexpected Qwen3.5-4B attention MLP geometry")


def _check_pools(base: SGLangGDNDrafter) -> None:
    """The CUDA pointer and state kernels use packed, vector-aligned rows."""
    dev = base.fast.lm_w.device
    r2t = base.paged.r2t
    if r2t.ndim != 2 or r2t.shape[1] <= BLOCK or not r2t.shape[0]:
        raise ValueError(
            "Expected a nonempty request table with space for a verification block"
        )
    slots = base.src_state[30].shape[0]
    rows = base.paged.k.shape[0]
    if not slots or not rows:
        raise ValueError("Empty Mamba or KV pool")

    def check(name: str, x: Tensor, shape: tuple[int, ...], dtype: torch.dtype) -> None:
        if (
            x.device != dev
            or x.dtype != dtype
            or x.shape != shape
            or not x.is_contiguous()
            or x.data_ptr() % 16
        ):
            raise ValueError(
                f"Batched LinearSpec requires contiguous, aligned {name} {shape} {dtype} on {dev}"
            )

    check("req_to_token", r2t, tuple(r2t.shape), torch.int32)
    for layer in base.fast.conv:
        check(
            "recurrent state",
            base.src_state[layer],
            (slots, 32, 128, 128),
            torch.float32,
        )
        conv = base.src_conv[layer]
        # Convolution uses actual strides; both window-major and channel-major
        # storage are valid. The last index always enumerates the three taps.
        if (
            conv.shape != (slots, 8192, 3)
            or conv.dtype != torch.bfloat16
            or conv.device != dev
        ):
            raise ValueError("Expected BF16 convolution histories [slots, 8192, 3]")
    for layer in base.fast.kv:
        for buf in base.lift_kv[layer]:
            check("paged KV", buf, (rows, 4, 256), torch.bfloat16)
    k, v = base.lift_kv[31]
    if (
        k.data_ptr() != base.paged.k.data_ptr()
        or v.data_ptr() != base.paged.v.data_ptr()
        or v.data_ptr() != base.ptr_loop.vbuf.data_ptr()
    ):
        raise ValueError("Lift, attention and pointer must share the layer-31 KV pool")


class BatchedGDNDrafter:
    mdelta: Tensor | None = None

    def __init__(self, base: SGLangGDNDrafter, max_b: int) -> None:
        if type(max_b) is not int or max_b not in BATCH_CAPS:
            raise ValueError(f"Expected a batch cap in {BATCH_CAPS}")
        _check_pools(base)
        dev = base.fast.lm_w.device
        self._logged = False
        from . import fast_kernels as fk, sglang_gdnb_kernels as kb
        from .fast_pass import pointer_split
        from .sglang_gdnb_head import BatchedHeadLoop

        self.base, self.fast = base, base.fast
        self.fk, self.kb = fk, kb
        self.max_b = max_b
        self.buckets = tuple(b for b in BUCKETS if b <= max_b)
        self.splits = {b: pointer_split(b) for b in base.buckets}
        self.classes = tuple(sorted({n for _, n in self.splits.values()}))
        self.sc_stride = max(c * n for c, n in self.splits.values())
        self.head = BatchedHeadLoop(base.ptr_loop, max_b)
        self.t32 = torch.ones(max_b, dtype=torch.int32, device=dev)
        self.anchor = torch.zeros(max_b, dtype=torch.long, device=dev)
        self.ridx = torch.zeros_like(self.anchor)
        self.midx = torch.zeros_like(self.anchor)
        self.out = torch.zeros(max_b, BLOCK - 1, dtype=torch.long, device=dev)
        # Physical length bound (zero = padding), split width/count and, only
        # for multimodal serving, a signed offset in the same pinned transfer.
        self.ctl = torch.zeros(
            4 if base.mrope else 3, max_b, dtype=torch.int32, device=dev
        )
        if base.mrope:
            self.mdelta = self.ctl[3]
        self._pinned = [
            torch.zeros_like(self.ctl, device="cpu", pin_memory=True) for _ in range(4)
        ]
        self._events = [torch.cuda.Event() for _ in self._pinned]
        self._ring = 0
        self._tail = torch.empty(base.paged.k.shape[0], dtype=torch.int32, device=dev)
        self._ok = torch.empty(2, dtype=torch.int32, device=dev)
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        logger.info(
            "LinearSpec batched: cap=%d, buckets=%s, fused lift, S0 pointer head",
            max_b,
            self.buckets,
        )

    @contextmanager
    def warmup_single(self) -> Iterator[None]:
        """Never overwrite pool row zero while warming up the single-request graph.

        The graph itself is recorded (not executed) with the real addresses.
        During warmup T=1, so no pointer successor can refer to a committed V.
        """
        base = self.base
        attn = self.fast.top[-1][2]
        # Match the real table's stride specialization before graph capture.
        base.ridx.zero_()
        table = torch.arange(base.r2t_w, device=self.t32.device, dtype=torch.int32)
        buf = base.paged.k.new_zeros(BLOCK + 1, 4, 256)
        scratch = base.pk.PagedKV(buf, torch.zeros_like(buf), table[None], base.ridx)
        original, flat = attn.paged, base.r2t_flat
        try:
            attn.paged, base.r2t_flat = scratch, table
            yield
        finally:
            attn.paged, base.r2t_flat = original, flat

    def _lift_rows(self, nb: int, positions: Tensor) -> Tensor:
        b, fast = self.base, self.fast
        model = fast.model
        freq = (positions - 1).float()[:, None] * b.inv_freq[None, :]
        z = self.kb.lift_inputs_b(
            self.anchor[:nb],
            model.embed_tokens.weight,
            self.t32[:nb],
            self.ridx[:nb],
            b.r2t_flat,
            b.r2t_w,
            [b.lift_kv[m] for m in fast.kv],
            freq.cos(),
            freq.sin(),
            [b.src_conv[m] for m in fast.conv],
            self.midx[:nb],
            fast.mx,
            fast.sx,
            model.top_lift_enc.weight.dtype,
        )
        x = model.top_lift_dec(model.top_lift_enc(z))
        return x.view(nb * BLOCK, -1).to(torch.bfloat16)

    def _lin(
        self, x: Tensor, w: Tensor, *, glu: bool = False, split: bool = False
    ) -> Tensor:
        # Small matrices keep the 16-row kernel's split-K accumulation order.
        # At 128+ rows cuBLAS produces one BF16 result rather than FP32 partials.
        if x.shape[0] >= 128:
            y = F.linear(x, w)
            return self.kb.glu_b(y) if glu else y
        return self.kb.linear_b(x, w, glu=glu, split=split)

    def _gdn(self, g: Any, x: Tensor, down: Tensor | None, layer: int, nb: int):
        fk = self.fk
        if down is None:
            h = fk.rms_norm(x, g.in_w, g.in_eps)
        else:
            h, x = fk.rms_norm(down, g.in_w, g.in_eps, residual=x)
        proj = self._lin(h, g.proj)
        s = g.spec
        core = x.new_empty(nb * BLOCK, s.num_v_heads * s.head_v_dim)
        self.kb.gdn_core_b(
            self.base.src_conv[layer],
            proj,
            g.conv_w,
            g.a_log,
            g.dt_bias,
            self.base.src_state[layer],
            self.midx[:nb],
            g.norm_w,
            core,
            num_k_heads=s.num_k_heads,
            num_v_heads=s.num_v_heads,
            head_k_dim=s.head_k_dim,
            head_v_dim=s.head_v_dim,
            eps=s.rms_eps,
        )
        h, x = fk.rms_norm(
            self._lin(core, g.out_w, split=True), g.post_w, g.post_eps, residual=x
        )
        down = self._lin(self._lin(h, g.gate_up, glu=True), g.down_w, split=True)
        return x, down

    def _attn(self, h: Any, x: Tensor, down: Tensor, pos: Tensor, nb: int):
        fk, kb = self.fk, self.kb
        hb, x = fk.rms_norm(down, h.attn_in_w, h.attn_in_eps, offset=True, residual=x)
        qkv = self._lin(hb, h.qkv)
        kv, t, ridx = self.base.paged, self.t32[:nb], self.ridx[:nb]
        q, lag = kb.attn_prep_b(
            qkv,
            h.q_norm_w,
            h.k_norm_w,
            h.lag_norm_w,
            h.inv_freq,
            pos,
            kv,
            t,
            ridx,
            self.ctl[0, :nb],
            heads=h.heads,
            kv_heads=h.kv_heads,
            lag_heads=h.lag_heads,
            head_dim=h.head_dim,
            eps=h.qk_eps,
            lag_eps=h.lag_eps,
        )
        o_in = kb.attention_pointer_b(
            q,
            lag,
            kv,
            t,
            ridx,
            self.ctl[1, :nb],
            self.ctl[2, :nb],
            qkv,
            topk=h.lag_topk,
            scale=h.scale,
            nsplit_max=self.classes[-1],
            sc_stride=self.sc_stride,
            classes=self.classes,
        )
        hh, x = fk.rms_norm(
            self._lin(o_in, h.o_w, split=True),
            h.attn_post_w,
            h.attn_post_eps,
            offset=True,
            residual=x,
        )
        act = self._lin(hh, h.attn_gate_up, glu=True)
        return x, self._lin(act, h.attn_down_w, split=True)

    def pass_b(self, nb: int) -> tuple[Tensor, Tensor]:
        """Draft text after prefill. All three M-RoPE axes coincide here."""
        # Shift only the rotary coordinates, including the inverse at T - 1.
        # The lift, attention, causal mask and pointer still address physical T.
        positions = self.t32[:nb].long()
        if self.mdelta is not None:
            positions = positions + self.mdelta[:nb]
        pos = (positions[:, None] + self.base.arange).reshape(-1)
        x = self._lift_rows(nb, positions)
        down = None
        for _, layer, g in self.fast.top[:3]:
            x, down = self._gdn(g, x, down, layer, nb)
        x, down = self._attn(self.fast.top[-1][2], x, down, pos, nb)
        hidden, _ = self.kb.rms_norm_shift_b(
            down, self.fast.verifier_w, self.fast.verifier_eps, x
        )
        return hidden, self._lin(hidden, self.fast.lm_w)

    def _run(self, nb: int) -> None:
        hidden, logits = self.pass_b(nb)
        tokens = self.head.run(
            hidden,
            logits,
            self.anchor[:nb],
            self.base.src_state[30],
            self.midx[:nb],
            self.t32[:nb],
            self.ridx[:nb],
        )
        self.out[:nb].copy_(tokens)

    @torch.inference_mode()
    def capture(self, graphs: bool = True) -> None:
        # No active verification reservations yet: disable *all* writes and
        # attention splits. T=1 makes the history lookup safe at step one.
        self.ctl.zero_()
        self.t32.fill_(1)
        self.anchor.zero_()
        self.ridx.zero_()
        self.midx.zero_()
        pool = torch.cuda.graph_pool_handle()
        side = torch.cuda.Stream()
        for nb in self.buckets:
            self._run(nb)
            if not graphs:
                continue
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(2):
                    self._run(nb)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                self._run(nb)
            torch.cuda.synchronize()
            self.graphs[nb] = graph
        logger.info("LinearSpec: captured %d batched draft graphs", len(self.graphs))

    def bucket_for(self, bs: int) -> int:
        if not 2 <= bs <= self.max_b:
            raise ValueError(
                f"Batched LinearSpec expects 2..{self.max_b} requests, got {bs}"
            )
        return next(nb for nb in self.buckets if bs <= nb)

    def _fill_control(
        self, host: Tensor, bs: int, nb: int, upper: list[int], deltas: list[int] | None
    ) -> None:
        if len(upper) != bs:
            raise ValueError("Expected one length bound per request")
        if self.mdelta is not None:
            if deltas is None or len(deltas) != bs:
                raise ValueError(
                    "Expected one M-RoPE delta per live request (zero for text)"
                )
        elif deltas is not None:
            raise ValueError("Unexpected M-RoPE deltas for a text-only drafter")
        for i, t in enumerate(upper):
            if type(t) is not int or not 1 <= t <= self.base.max_context + BLOCK:
                raise ValueError(f"Invalid LinearSpec prefix length bound: {t}")
            # The scheduler may supply a conservative next-verification bound.
            t = min(t, self.base.max_context)
            if deltas is not None:
                d = deltas[i]
                if type(d) is not int or not 1 - t <= d <= MAX_CONTEXT:
                    raise ValueError("Invalid M-RoPE delta for the committed prefix")
                host[3, i] = d
            chunk, count = self.splits[self.base.bucket(t)]
            host[0, i], host[1, i], host[2, i] = t, chunk, count
        if nb > bs:
            # Padding reads a copy of request zero, but never writes its KV.
            host[:3, bs:nb].zero_()
            if deltas is not None:
                host[3, bs:nb].fill_(deltas[0])

    @torch.inference_mode()
    def draft(
        self,
        prefix_lens: Tensor,
        bonus: Tensor,
        req_pool_indices: Tensor,
        mamba_indices: Tensor,
        t_upper: list[int],
        out: Tensor,
        deltas: list[int] | None = None,
    ) -> None:
        """Fill live rows only; an over-cap or malformed batch is never split."""
        inputs = (prefix_lens, bonus, req_pool_indices, mamba_indices)
        bs = prefix_lens.numel()
        nb = 1 if bs == 1 else self.bucket_for(bs)
        if (
            out.shape != (bs, BLOCK - 1)
            or out.device != self.out.device
            or out.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(
                "Expected integer draft output [B, 15] on the model device"
            )
        for t in inputs:
            if (
                t.shape != (bs,)
                or t.device != self.out.device
                or t.dtype not in (torch.int32, torch.int64)
            ):
                raise ValueError("Expected integer vectors [B] on the model device")
        i = self._ring
        host, event = self._pinned[i], self._events[i]
        # Don't recycle a pinned source until its preceding H2D copy is done.
        event.synchronize()
        self._fill_control(host, bs, nb, t_upper, deltas)
        self.ctl.copy_(host, non_blocking=True)
        event.record()
        self._ring = (i + 1) % len(self._pinned)
        b = self.base
        self.kb.check_inputs(
            *inputs,
            self.ctl[0],
            b.paged.r2t,
            b.tok_hist,
            self._tail,
            self._ok,
            b.src_state[30].shape[0],
            b.max_context,
            max(t_upper),
            delta=self.mdelta,
        )
        if bs == 1:
            delta = deltas[0] if deltas is not None else 0
            b._draft_single(*inputs, min(t_upper[0], b.max_context), out[0], delta)
            return
        for dst, src in zip(
            (self.t32, self.anchor, self.ridx, self.midx), inputs, strict=True
        ):
            dst[:bs].copy_(src)
            if nb > bs:
                dst[bs:nb].copy_(dst[:1].expand(nb - bs))
        graph = self.graphs.get(nb)
        if graph is None:
            self._run(nb)
        else:
            graph.replay()
        out.copy_(self.out[:bs])
        if not self._logged:
            logger.info(
                "LinearSpec batched draft executed: batch=%d bucket=%d graph=%s",
                bs,
                nb,
                graph is not None,
            )
            self._logged = True
