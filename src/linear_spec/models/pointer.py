# Copyright (c) Meta Platforms, Inc. and affiliates.

"""The closed-loop bigram pointer of a sequential head.

At head step ``j`` (slot ``j`` predicts the token at ``a + j``) the head knows
the path up to slot ``j - 1``: the document up to the anchor ``a`` and the
path's tokens ``y_1 .. y_{j-1}`` (``y_0`` is the anchor's token). The pointer
looks up the bigram ``(y_{j-2}, y_{j-1})`` in that prefix and returns the most
recent match's successor: its token, and its position, so that the head can
read the target's last attention value there from the KV cache it already reads.

- Serving keys the lookup per tree node, on the node's own path
  (``path_pointer`` is the per-node reference).
- Training is teacher-forced: on every counted event the path is the true
  continuation, so the prefix of slot ``j`` is the document up to
  ``a + j - 1`` and the lookup depends on that position alone. One sort over
  the packed sequence (``bigram_matches``) serves every anchor and slot
  (``slot_pointers``).

Besides the successor, each slot gets the gate's scalar features
(``SLOT_FEATURES``): whether the pointer fires, the match's recency, its length
(how many tokens before the bigram also match), whether the successor lies in
the context (where the target's KV holds its value) or in the path, whether the
bigram's previous occurrence had the same successor, and the slot index.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor

# Token ids are packed into sort keys with this many bits (Qwen3.5: 248,320 < 2**18).
VOCAB_BITS = 18
# Extra matched tokens before the bigram that the match length counts.
MAX_EXTRA = 6
# Slot features, in order (``slot_pointers``, ``path_pointer``).
FEATURE_NAMES = (
    "found",
    "log_distance",
    "length_2",
    "length_3",
    "length_4",
    "length_5_plus",
    "successor_in_context",
    "has_previous",
    "previous_agrees",
    "slot",
)
SLOT_FEATURES = len(FEATURE_NAMES)
IN_CONTEXT = FEATURE_NAMES.index("successor_in_context")
_LOG_SCALE = math.log1p(65536.0)


class PointerInputs(NamedTuple):
    """A head's pointer inputs for ``N`` blocks of ``C`` slots."""

    ids: Tensor  # [N, C] the successor's token (0 where the pointer does not fire)
    found: Tensor  # [N, C] bool, the pointer fires
    values: Tensor  # [N, C, kv_heads, head_dim] the target's value at the successor (0 outside the context)
    features: Tensor  # [N, C, SLOT_FEATURES + 1] slot features, then the base logit of the successor / 16


@torch.compiler.disable
def bigram_matches(ids: Tensor, documents: Tensor) -> Tensor:
    """``match [T]`` for a packed sequence ``ids [T]`` with ``documents [T]``:
    for each position ``p``, the latest ``q < p`` in ``p``'s document with
    ``(ids[q - 1], ids[q]) == (ids[p - 1], ids[p])``, else -1. One stable sort
    of the bigram keys: within a key, positions stay in order, so each
    position's match is its predecessor in the sorted order."""
    t = ids.shape[0]
    pos = torch.arange(t, device=ids.device)
    ids = ids.long()
    docs = documents.long()
    valid = pos >= 1
    valid[1:] &= docs[1:] == docs[:-1]
    key = (docs << (2 * VOCAB_BITS)) | (ids.roll(1) << VOCAB_BITS) | ids
    key = torch.where(valid, key, -1 - pos)  # a bigram across documents matches nothing
    order = torch.sort(key, stable=True).indices
    ordered = key[order]
    same = torch.zeros_like(valid)
    same[1:] = ordered[1:] == ordered[:-1]
    match = torch.full_like(pos, -1)
    match[order] = torch.where(same, order.roll(1), -1)
    return match


def _features(
    found: Tensor,
    distance: Tensor,
    extra: Tensor,
    in_context: Tensor,
    has_previous: Tensor,
    previous_agrees: Tensor,
    slot: Tensor,
    block: int,
) -> Tensor:
    """The ``SLOT_FEATURES`` scalar features, zero where the pointer does not fire."""
    f = found.float()
    length = 2 + extra
    cols = [
        f,
        torch.log1p(distance.float().clamp(min=0)) / _LOG_SCALE,
        (length == 2).float(),
        (length == 3).float(),
        (length == 4).float(),
        (length >= 5).float(),
        in_context.float(),
        has_previous.float(),
        previous_agrees.float(),
        slot.float() / max(block - 1, 1),
    ]
    return torch.stack(cols, dim=-1) * f[..., None]


@torch.compiler.disable
def slot_pointers(
    ids: Tensor, documents: Tensor, anchors: Tensor, block: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Teacher-forced pointers of every block slot: ``found [N, C]`` (bool),
    ``successor [N, C]`` (its position in the packed sequence, 0 where none) and
    ``features [N, C, SLOT_FEATURES]``, for ``anchors [N]`` of a packed sequence
    ``ids [T]`` / ``documents [T]``. Slot ``j`` looks up the bigram ending at
    ``p = a + j - 1`` (its previous token); slot 0 has none."""
    t = ids.shape[0]
    device = ids.device
    match = bigram_matches(ids, documents)
    slots = torch.arange(block, device=device)
    p = anchors[:, None] + slots - 1
    pc = p.clamp(0, t - 1)
    inside = (slots >= 1) & (p < t) & (documents[pc] == documents[anchors][:, None])
    q = match[pc]
    found = inside & (q >= 0)
    qc = q.clamp(min=1)
    successor = torch.where(found, qc + 1, 0)
    # Match length: tokens before the bigram that also match, in the document.
    ok = found.clone()
    extra = torch.zeros_like(p)
    for i in range(1, MAX_EXTRA + 1):
        a_pos, b_pos = qc - 1 - i, pc - 1 - i
        ac, bc = a_pos.clamp(min=0), b_pos.clamp(min=0)
        ok = ok & (a_pos >= 0) & (documents[ac] == documents[pc]) & (ids[ac] == ids[bc])
        extra = extra + ok.long()
    q2 = match[qc]
    has_previous = found & (q2 >= 0)
    q2c = q2.clamp(min=0)
    previous_agrees = has_previous & (ids[(q2c + 1).clamp(max=t - 1)] == ids[successor])
    in_context = found & (successor < anchors[:, None])
    features = _features(
        found,
        torch.where(found, pc - qc, 0),
        extra,
        in_context,
        has_previous,
        previous_agrees,
        slots.expand_as(p),
        block,
    )
    return found, successor, features


class PathPointer(NamedTuple):
    """``path_pointer``'s result for one tree node (positions in the document)."""

    found: bool
    successor: int  # position of the successor (-1 if none)
    token: int  # the successor's token (-1 if none)
    features: list[float]  # SLOT_FEATURES


def path_pointer(
    document: Sequence[int], anchor: int, path: Sequence[int], block: int = 16
) -> PathPointer:
    """The pointer of the head step after the tree node with ``path``
    (``y_1 .. y_{j-1}``, possibly empty) below the anchor at position ``anchor``
    of ``document`` (whose tokens after the anchor are not read; positions
    count from the document's start), in blocks of ``block`` slots: the latest
    occurrence of the bigram ``(y_{j-2}, y_{j-1})`` in the document up to the
    anchor followed by the path, and its successor. The per-node reference of
    the serving lookup (a direct scan)."""
    z = [int(x) for x in document[: anchor + 1]] + [int(y) for y in path]
    p = len(z) - 1
    j = len(path) + 1
    none = PathPointer(False, -1, -1, [0.0] * SLOT_FEATURES)
    if p < 1:
        return none
    hits = [q for q in range(1, p) if (z[q - 1], z[q]) == (z[p - 1], z[p])]
    if not hits:
        return none
    q = hits[-1]
    s = q + 1
    extra = 0
    for i in range(1, MAX_EXTRA + 1):
        if q - 1 - i < 0 or z[q - 1 - i] != z[p - 1 - i]:
            break
        extra += 1
    has_previous = len(hits) > 1
    agrees = has_previous and z[hits[-2] + 1] == z[s]
    feats = _features(
        torch.tensor(True),
        torch.tensor(p - q),
        torch.tensor(extra),
        torch.tensor(s < anchor),
        torch.tensor(has_previous),
        torch.tensor(agrees),
        torch.tensor(j),
        block,
    )
    return PathPointer(True, s, z[s], feats.tolist())
