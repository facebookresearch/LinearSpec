# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Teacher-forced accepted length per anchor, stratified by context length and
copy rate.

A draft block starts at anchor ``a`` (slot 0, the last accepted token) and
proposes slots ``1 .. C-1``. Under greedy verification the target accepts the
leading slots whose draft token equals its own argmax given the true prefix,
so ``tau = 1 + leading matches`` (the bonus token plus the accepted drafts).
Buckets follow the SWA window ``W``: fewer than ``W`` context tokens before the
anchor, ``W .. 4W - 1``, and at least ``4W``.

Copy rate is the fraction of the block's valid slots whose true token ends an
n-gram that occurs in the context ``tokens[: a + 1]``; the far copy rate counts
only slots whose latest such occurrence lies more than ``W`` tokens before the
anchor, i.e. retrievable from the context but not from a sliding window. Both
are split at 0.25 and 0.75.

Records are one dict per anchor: ``sample``, ``anchor``, ``context``,
``bucket``, ``tau``, ``accepted`` (0/1 per slot ``1 .. C-1``), and optionally
``copy`` and ``copy_far``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

BUCKETS = ("lt_w", "w_4w", "ge_4w")
COPY_BUCKETS = ("copy_low", "copy_mid", "copy_high")
FAR_BUCKETS = ("far_low", "far_mid", "far_high")
Record = Mapping[str, Any]


def acceptance(draft: Tensor, target: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
    """``draft``, ``target`` ``[N, C]`` token ids and ``valid [N, C]`` (slot 0 is
    the anchor and ignored) -> ``(tau [N], accepted [N, C - 1])``: slot ``k`` is
    accepted iff slots ``1 .. k`` all match and are valid."""
    match = (draft[:, 1:] == target[:, 1:]) & valid[:, 1:].bool()
    accepted = torch.cumprod(match.long(), dim=1)
    return 1 + accepted.sum(dim=1), accepted


def context_bucket(context: Tensor, window: int) -> Tensor:
    """Index into ``BUCKETS``: 0 below ``W``, 1 below ``4W``, 2 otherwise."""
    return (context >= window).long() + (context >= 4 * window).long()


def copy_flags(
    tokens: Tensor, anchors: Tensor, block: int, ngram: int, window: int
) -> tuple[Tensor, Tensor]:
    """``tokens [L]``, ``anchors [N]`` -> ``(copy, far)``, each ``[N, C - 1]``
    over slots ``1 .. C-1``: whether the ``ngram``-gram ending at the slot's
    true token occurs in the context ``tokens[: a + 1]``, and whether its latest
    occurrence there ends more than ``window`` tokens before the anchor. Slots
    past the end are False."""
    length, device = tokens.shape[0], tokens.device
    slots = anchors[:, None] + torch.arange(1, block, device=device)
    if length < ngram:
        none = torch.zeros_like(slots, dtype=torch.bool)
        return none, none
    _, ids = torch.unique(tokens.unfold(0, ngram, 1), dim=0, return_inverse=True)
    ends = torch.arange(ngram - 1, length, device=device)
    order = torch.argsort(ids * length + ends)
    same_ids, same_ends = ids[order], ends[order]
    # prev[e]: the latest earlier end of the n-gram ending at e, or -1
    prev = torch.full((length,), -1, dtype=torch.long, device=device)
    prev[same_ends[1:]] = torch.where(same_ids[1:] == same_ids[:-1], same_ends[:-1], -1)
    a = anchors[:, None]
    last = prev[slots.clamp(max=length - 1)]
    for _ in range(block - 1):  # skip occurrences inside the block itself
        last = torch.where(last > a, prev[last.clamp(min=0)], last)
    copy = (slots < length) & (last >= 0)
    return copy, copy & (a - last > window)


def fraction_bucket(fraction: float) -> int:
    """Index into ``COPY_BUCKETS`` / ``FAR_BUCKETS``."""
    return int(fraction >= 0.25) + int(fraction >= 0.75)


def _by_bucket(records: Sequence[Record]) -> dict[str, list[Record]]:
    groups: dict[str, list[Record]] = defaultdict(list)
    for r in records:
        groups[BUCKETS[int(r["bucket"])]].append(r)
        if "copy" in r:
            groups[COPY_BUCKETS[fraction_bucket(float(r["copy"]))]].append(r)
            groups[FAR_BUCKETS[fraction_bucket(float(r["copy_far"]))]].append(r)
    groups["all"] = list(records)
    return groups


def summarize(records: Sequence[Record]) -> dict[str, dict[str, Any]]:
    """Per stratum (context, copy and far-copy buckets, and ``all``): anchor
    count, mean tau, and per-slot conditional acceptance
    ``P(slot k accepted | slot k - 1 accepted)``."""
    out = {}
    for name, rs in _by_bucket(records).items():
        if not rs:
            continue
        acc = torch.tensor([r["accepted"] for r in rs], dtype=torch.float64)
        reached = torch.cat([torch.ones_like(acc[:, :1]), acc[:, :-1]], dim=1)
        out[name] = {
            "anchors": len(rs),
            "tau": sum(float(r["tau"]) for r in rs) / len(rs),
            "slot_acceptance": (acc.sum(0) / reached.sum(0).clamp(min=1)).tolist(),
        }
    return out


def greedy_chain(records: Sequence[Record]) -> dict[object, list[Record]]:
    """Per sample, the anchors greedy speculative decoding visits: from the
    sample's first anchor, each step's block accepts ``tau`` tokens and the next
    block starts ``tau`` later. Needs every anchor evaluated (``linear_spec.eval.evaluate``); the chain stops at the first anchor without a record.
    """
    by_sample: dict[object, dict[int, Record]] = defaultdict(dict)
    for r in records:
        by_sample[r["sample"]][int(r["anchor"])] = r
    chains = {}
    for sample, rows in by_sample.items():
        chain, a = [], min(rows)
        while a in rows:
            chain.append(rows[a])
            a += int(rows[a]["tau"])
        chains[sample] = chain
    return chains


def greedy_al(records: Sequence[Record]) -> dict[str, dict[str, float]]:
    """Accepted length per decoding step along ``greedy_chain``, per context
    bucket and ``all``: accepted tokens / steps, pooled over samples (the
    usual AL), and the mean of per-sample ALs."""
    chains = greedy_chain(records)
    out = {}
    for name, rs in _by_bucket([r for c in chains.values() for r in c]).items():
        if name not in BUCKETS and name != "all":
            continue
        per_sample: dict[object, list[int]] = defaultdict(list)
        for r in rs:
            per_sample[r["sample"]].append(int(r["tau"]))
        taus = [t for ts in per_sample.values() for t in ts]
        if taus:
            out[name] = {
                "steps": len(taus),
                "al": sum(taus) / len(taus),
                "al_sample_mean": sum(sum(t) / len(t) for t in per_sample.values())
                / len(per_sample),
            }
    return out
