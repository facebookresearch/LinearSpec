# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Device-resident PyTorch alternative to the persistent SM80 pointer head.

Other parts of the SGLang worker still use Triton, paged attention and FlashInfer.
This head trades the persistent kernel's speed for ordinary tensor operations.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor

from ..models.pointer import MAX_EXTRA, PointerInputs, _features

if TYPE_CHECKING:
    from ..speculators_ext.markov import GDNMarkovHead


def lookup(
    ids: Tensor,
    anchor: Tensor,
    slot: int,
    block: int,
    ends: Tensor,
    pages: Tensor,
    values: Tensor,
    logits: Tensor,
) -> PointerInputs:
    """Find the latest two earlier bigrams. All indices stay on the device.

    ``ids`` is a private row containing the committed prefix, the anchor and
    previous proposals. Stale slots after the current bigram cannot match.
    Only a successor strictly before the anchor owns a committed KV row.
    """
    pos = anchor + slot - 1
    hits = (ends < pos) & (ids[:-1] == ids[pos - 1]) & (ids[1:] == ids[pos])
    last = torch.where(hits, ends, 0).amax().view(1)
    earlier = torch.where(hits & (ends < last), ends, 0).amax().view(1)
    found = last > 0
    successor = torch.where(found, last + 1, 0)
    token = torch.where(found, ids[successor], 0).long()
    in_context = found & (successor < anchor)
    # Do not dereference a page for uncommitted or missing successors.
    offset = torch.where(in_context, successor, 0)
    loc = torch.where(in_context, pages[offset].long(), 0)
    value = torch.where(in_context[:, None, None], values[loc], 0)
    extra = torch.zeros_like(pos)
    match = found
    for i in range(2, 2 + MAX_EXTRA):
        match = (
            match
            & (last >= i)
            & (ids[(last - i).clamp_min(0)] == ids[(pos - i).clamp_min(0)])
        )
        extra = extra + match.long()
    features = _features(
        found,
        pos - last,
        extra,
        in_context,
        earlier > 0,
        (earlier > 0) & (ids[earlier + 1] == token),
        torch.full_like(pos, slot),
        block,
    )
    base = logits.gather(1, token[:, None]).float() * found[:, None] / 16
    return PointerInputs(token, found, value, torch.cat([features, base], dim=1))


class TorchPointerLoop:
    """One request at a time, using the same ranked-token policy as serving."""

    def __init__(
        self,
        head: GDNMarkovHead,
        subset: Tensor,
        history: Tensor,
        row: Tensor,
        length: Tensor,
        request_to_token: Tensor,
        values: Tensor,
    ) -> None:
        if head.pointer is None:
            raise ValueError("Expected a LinearSpec bigram pointer")
        self.head = head
        self.vocab = head.bias.weight.size(0)
        self.subset = subset.to(device=history.device, dtype=torch.long)
        self.weights = head.bias.weight.index_select(0, self.subset)
        self.history, self.row, self.length = history, row, length
        self.request_to_token, self.values = request_to_token, values

    def __call__(
        self,
        hidden: Tensor,
        logits: Tensor,
        anchor: Tensor,
        state0: Tensor,
        *,
        bucket: int,
    ) -> Tensor:
        block = hidden.size(1)
        length = self.length.long()
        # Copy only one active row. The original history and target state are
        # never modified; the worker writes the accepted prefix after verify.
        ids = self.history[:, :bucket].index_select(0, self.row)[0].long()
        pages = self.request_to_token[:, :bucket].index_select(0, self.row)[0]
        ends = torch.arange(1, ids.numel(), device=ids.device)
        prev = anchor.reshape(1)
        state = self.head.initial_state(state0)
        choices = []
        for slot in range(1, block):
            ids.scatter_(0, length + slot - 1, prev)
            h = hidden[:, slot]
            scores = logits[:, slot].float().clone()
            inputs = lookup(ids, length, slot, block, ends, pages, self.values, scores)
            low, state = self.head.step_low_rank(prev, h, state)
            low, boost = self.head.pointer(
                low, h, self.head.token, self.head.bias.weight, inputs
            )
            # The base vocabulary is not truncated. Only the learned bias is
            # restricted to the ranked subset; the exact boost can go anywhere.
            adjusted = (
                scores.index_select(1, self.subset)
                + F.linear(low, self.weights).float()
            )
            scores.index_copy_(1, self.subset, adjusted)
            if boost is not None:
                scores.scatter_add_(1, inputs.ids[:, None], boost[:, None])
            prev = scores.argmax(-1)
            choices.append(prev)
        return torch.stack(choices, dim=1)
