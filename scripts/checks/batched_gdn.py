# Copyright (c) Meta Platforms, Inc. and affiliates.
"""Offline LinearSpec check on a full A100 or opted-in H100 96 GB. Uses local weights.

PYTHONPATH=$PWD/src HF_HUB_OFFLINE=1 python scripts/checks/batched_gdn.py \
    --target "$MODEL" --draft "$DRAFT" --token-rank "$TOKEN_RANK" --cap 4
Use --cap 16 for padded 9/13/15 and the cuBLAS switch, --cap 32 for all.
Optional --eager skips capture. --longest 32769 adds a long split bucket.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import logging
import os
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import torch.nn.functional as F

from linear_spec.runtime.sglang_gdn import SGLangGDNDrafter


def fake_runner(cap, lengths):
    # Every logical position gets an independent random physical page.
    # Unused positions, including request zero, deliberately have no mapping.
    width = max(lengths) + 32
    rows = sum(t + 16 for t in lengths) + 17
    pages = torch.randperm(rows - 1, dtype=torch.int32, device="cuda") + 1
    table = torch.full((cap + 1, width), -1, dtype=torch.int32, device="cuda")
    start = 0
    for r, length in enumerate(lengths, 1):
        table[r, : length + 16] = pages[start : start + length + 16]
        start += length + 16

    def bf(*shape, scale=1.0):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda").mul_(scale)

    kv = {m: (bf(rows, 4, 256), bf(rows, 4, 256, scale=0.5)) for m in (27, 31)}
    cache = NS(
        temporal=torch.randn(3, cap + 1, 32, 128, 128, device="cuda").mul_(0.03),
        conv=[bf(3, cap + 1, 8192, 3, scale=0.5)],
    )
    return (
        NS(
            req_to_token_pool=NS(
                req_to_token=table,
                mamba_map={28: 0, 29: 1, 30: 2},
                mamba_pool=NS(mamba_cache=cache),
            ),
            token_to_kv_pool=NS(
                get_key_buffer=lambda m: kv[m][0], get_value_buffer=lambda m: kv[m][1]
            ),
            max_running_requests=cap,
        ),
        kv,
        cache,
    )


def exact_overrides(batched):
    # Test-only reference arithmetic: per-request cuBLAS lift and hidden
    # projections, Triton split K elsewhere. The batched kernels (incl. head,
    # attention, pool reads and fused lift gather) are still tested together.
    stack = ExitStack()
    for layer in (batched.fast.model.top_lift_enc, batched.fast.model.top_lift_dec):

        def single_linear(x, mod=layer):
            return torch.cat(
                [F.linear(row, mod.weight, mod.bias) for row in x.split(1)]
            )

        stack.enter_context(patch.object(layer, "forward", single_linear))

    def projections(hidden, b):
        head = batched.head
        for i, h in enumerate(hidden.split(16)):
            torch.mm(h, head.w.w_hid.t(), out_dtype=torch.float32, out=head.phid[i])
            torch.mm(h, head.smem.whid.t(), out_dtype=torch.float32, out=head.ghid[i])
        head.ghid[:b].add_(head.smem.bg)

    stack.enter_context(patch.object(batched.head, "_projections", projections))
    stack.enter_context(patch.object(batched, "_lin", batched.kb.linear_b))
    stack.enter_context(patch.object(batched, "graphs", {}))
    return stack


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("target", "draft", "token-rank"):
        p.add_argument("--" + arg, required=True)
    p.add_argument("--cap", type=int, choices=[2, 4, 8, 16, 32], default=4)
    p.add_argument("--longest", type=int, default=2049)
    p.add_argument("--eager", action="store_true")
    p.add_argument(
        "--mrope",
        action="store_true",
        help="Mix distinct rotary offsets with text-only rows",
    )
    p.add_argument("--seed", type=int, default=29)
    args = p.parse_args()
    if not 1025 <= args.longest <= 141312:
        p.error("use 1025..141312 for --longest")
    if not __debug__:
        p.error("Run without -O: correctness assertions must be enabled")
    if not torch.cuda.is_available():
        p.error("Requires a supported CUDA device; see docs/gpu_checks.md")
    from linear_spec.runtime.serve import _check_fused_device

    _check_fused_device()
    logging.basicConfig(level=logging.INFO)
    torch.manual_seed(args.seed)
    cap = args.cap
    os.environ.update(
        LINEAR_SPEC_TARGET=args.target,
        LINEAR_SPEC_TOKEN_RANK=args.token_rank,
        LINEAR_SPEC_BATCHED="1",
        LINEAR_SPEC_BATCH_MAX=str(cap),
        LINEAR_SPEC_HEAD_BACKEND="persistent",
        LINEAR_SPEC_MULTIMODAL=str(int(args.mrope)),
        LINEAR_SPEC_MROPE=str(int(args.mrope)),
        LINEAR_SPEC_MEMORY_EFFICIENT="0",
    )
    lengths = (
        [args.longest]
        + [1, 1008, 1009, 17, 129, 250, 1024, 2, 127, 128, 999, 42, 19, 1010, 8] * 3
    )[:cap]
    runner, kv, cache = fake_runner(cap, lengths)
    table = runner.req_to_token_pool.req_to_token
    d = SGLangGDNDrafter(args.draft, args.longest)
    d.attach(runner)
    batch = d.batched
    assert batch is not None
    originals = [
        t.clone() for t in (cache.temporal, cache.conv[0], table, *kv[27], *kv[31])
    ]

    def immutable():
        for u, v in zip(
            (cache.temporal, cache.conv[0], table, *kv[27]), originals[:5], strict=True
        ):
            assert torch.equal(u, v), "modified committed state or lift-only KV"

    d.capture(graphs=not args.eager)
    torch.cuda.synchronize()
    immutable()
    assert all(
        torch.equal(x, y) for x, y in zip(kv[31], originals[5:], strict=True)
    ), "capture touched the real pool"
    if not args.eager:
        assert set(batch.graphs) == set(batch.buckets)

    def check(size, flip=False):
        order = list(range(1, size + 1))
        if flip:
            order.reverse()
        upper = [lengths[r - 1] for r in order]
        # Distinct request-local rotary deltas must follow the permutation, not
        # the batch index. KV slots are still addressed by physical length.
        offsets = (
            [-(min(lengths[r - 1] - 1, 19 * (r % 5))) for r in order]
            if args.mrope
            else [0] * size
        )
        t = torch.tensor(upper, device="cuda", dtype=torch.int32)
        rows = torch.tensor(order, device="cuda", dtype=torch.int64)
        mids = (cap + 1 - rows).to(torch.int32)
        anchors = torch.full((size, 16), -1, device="cuda", dtype=torch.long)
        anchors[:, 0] = rows + 100
        inputs = (t, anchors[:, 0], rows, mids)
        out = torch.full_like(anchors, -3)
        d.tok_hist.fill_(-33)
        for r, length in zip(order, upper, strict=True):
            # A repeated bigram ending at T. Make its earlier successor
            # alternate between a subset and an outside-subset token.
            hist = (
                (torch.arange(length, device="cuda", dtype=torch.int32) % 7) + r + 100
            )
            if length >= 8:
                hist[-1] = r + 200
                hist[-6] = r + 200
                hist[-5] = r + 100
                hist[-4] = (
                    batch.head.sub_s[19]
                    if r % 2
                    else (~batch.head.inside.bool()).nonzero()[0, 0]
                )
            d.tok_hist[r, :length] = hist
        history = d.tok_hist.clone()
        active = table[
            rows[:, None], t[:, None] + torch.arange(16, device="cuda")
        ].long()
        untouched = torch.ones(len(kv[31][0]), dtype=torch.bool, device="cuda")
        untouched[active] = False

        def reset():
            for x, y in zip(kv[31], originals[5:], strict=True):
                x.copy_(y)

        def tails():
            return tuple(x[active].clone() for x in kv[31])

        def check_writes():
            for x, y in zip(kv[31], originals[5:], strict=True):
                assert torch.equal(
                    x[untouched], y[untouched]
                ), "write outside a live reservation"
            assert torch.equal(history, d.tok_hist), "history mutation"
            assert (out[:, 0] == -3).all(), "overwrote anchor slot"
            immutable()

        def draft():
            reset()
            out[:, 1:].fill_(-5)
            d.draft(*inputs, upper, out[:, 1:], offsets if args.mrope else None)
            torch.cuda.synchronize()
            check_writes()
            assert ((out[:, 1:] >= 0) & (out[:, 1:] < 248320)).all()
            return out[:, 1:].clone(), tails()

        real, actual_kv = draft()
        with patch.object(batch, "graphs", {}):
            eager, eager_kv = draft()
        assert torch.equal(real, eager), "captured / eager drafts differ"
        assert all(
            torch.equal(x, y) for x, y in zip(eager_kv, actual_kv, strict=True)
        ), "captured / eager KV differs"
        reset()
        reference = torch.empty_like(real)
        gates = torch.zeros(size, 15, device="cuda")
        for j, limit in enumerate(upper):
            d._draft_single(
                *(x[j : j + 1] for x in inputs), limit, reference[j], offsets[j]
            )
            gates[j] = d.ptr_loop.fires[1:]
        ref_kv = tails()
        check_writes()
        if size == 1:
            assert torch.equal(reference, real)
        else:
            with exact_overrides(batch):
                exact, exact_kv = draft()
            assert all(
                torch.equal(x, y) for x, y in zip(exact_kv, ref_kv, strict=True)
            ), "reference arithmetic A31 KV mismatch"
            assert torch.equal(exact, reference), (
                "reference arithmetic draft mismatch",
                torch.where(exact != reference),
            )
            assert torch.equal(
                batch.head.fires[:size, 1:], gates
            ), "pointer gate mismatch"
        print(
            f"B={size} reverse={flip}: exact OK, nonzero gates={int((gates > 0).sum())}, "
            f"production vs replay differing rows={int((real != reference).any(dim=1).sum())}",
            flush=True,
        )
        return real

    for size in sorted({1, 2, 3, 4, 7, 8, 9, 13, 15, 16, 17, 25, 31, 32, cap}):
        if size > cap:
            continue
        real = check(size)
        if size > 1:
            assert torch.equal(
                real, check(size, True).flip(0)
            ), "request permutation changed proposals"
    check(1)
    print("PASS", flush=True)


if __name__ == "__main__":
    main()
