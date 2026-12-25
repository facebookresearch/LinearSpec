# Copyright (c) Meta Platforms, Inc. and affiliates.

"""The head pointer's bigram lookup (``models.pointer``): the teacher-forced
lookup of every block slot against the per-node reference, with matches in the
context and in the block's path."""

from __future__ import annotations

import unittest

import torch
from linear_spec.models import pointer

BLOCK = 6


def _scan(tokens: list[int], docs: list[int]) -> list[int]:
    """The latest earlier in-document occurrence of each position's bigram."""
    out = []
    for p in range(len(tokens)):
        found = -1
        if p >= 1 and docs[p - 1] == docs[p]:
            for q in range(p - 1, 0, -1):
                if docs[q - 1] == docs[q] == docs[p] and (tokens[q - 1], tokens[q]) == (
                    tokens[p - 1],
                    tokens[p],
                ):
                    found = q
                    break
        out.append(found)
    return out


def _packed(seed: int, vocab: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """A packed sequence of four documents over a small vocabulary (many
    repeated bigrams), one of them periodic (matches inside every block)."""
    gen = torch.Generator().manual_seed(seed)
    lengths = [23, 2, 31, 19]
    parts = [torch.randint(0, vocab, (n,), generator=gen) for n in lengths]
    parts[3] = torch.tensor([5, 6, 7] * 7)[: lengths[3]]
    docs = torch.cat([torch.full((n,), i) for i, n in enumerate(lengths)])
    return torch.cat(parts), docs


class BigramMatchesTest(unittest.TestCase):
    def test_matches_a_scan(self) -> None:
        for seed in range(5):
            ids, docs = _packed(seed)
            got = pointer.bigram_matches(ids, docs)
            with self.subTest(seed=seed):
                self.assertEqual(got.tolist(), _scan(ids.tolist(), docs.tolist()))
                self.assertGreater(int((got >= 0).sum()), 20)


class SlotPointersTest(unittest.TestCase):
    def test_teacher_forced_slots_match_the_per_node_reference(self) -> None:
        """Every anchor and slot: the vectorized lookup equals the per-node scan
        over the document up to the anchor plus the slot's path (the true
        tokens, as teacher forcing feeds), including matches and successors
        inside the path, and none across documents."""
        in_path = in_context = 0
        for seed in range(4):
            ids, docs = _packed(seed)
            t = ids.shape[0]
            anchors = torch.arange(t)  # every position, also near document ends
            found, successor, features = pointer.slot_pointers(
                ids, docs, anchors, BLOCK
            )
            starts = {int(d): int((docs == d).nonzero()[0]) for d in docs.unique()}
            for a in range(t):
                doc = int(docs[a])
                start = starts[doc]
                document = ids[docs == doc].tolist()
                for j in range(BLOCK):
                    p = a + j - 1
                    if j == 0 or p >= t or int(docs[p]) != doc:
                        self.assertFalse(bool(found[a, j]), (seed, a, j))
                        continue
                    path = ids[a + 1 : p + 1].tolist()
                    want = pointer.path_pointer(document, a - start, path, BLOCK)
                    with self.subTest(seed=seed, anchor=a, slot=j):
                        self.assertEqual(bool(found[a, j]), want.found)
                        if want.found:
                            self.assertEqual(
                                int(successor[a, j]) - start, want.successor
                            )
                            self.assertEqual(int(ids[successor[a, j]]), want.token)
                            in_path += want.successor > a - start
                            in_context += want.successor < a - start
                        torch.testing.assert_close(
                            features[a, j],
                            torch.tensor(want.features),
                            rtol=0,
                            atol=1e-6,
                        )
        self.assertGreater(in_path, 50)
        self.assertGreater(in_context, 50)


class PathPointerTest(unittest.TestCase):
    def test_lookup_is_keyed_per_node_path(self) -> None:
        """Siblings with different paths get their own successors; a bigram that
        recurs inside the path points into the path, where the KV holds no value."""
        doc = [1, 2, 3, 9, 1, 4, 8, 7]  # anchor: the last token (7, at 7)
        a = len(doc) - 1
        left = pointer.path_pointer(doc, a, [1, 2])  # bigram (1, 2) -> 3 at 2
        right = pointer.path_pointer(doc, a, [1, 4])  # bigram (1, 4) -> 8 at 6
        self.assertEqual((left.successor, left.token), (2, 3))
        self.assertEqual((right.successor, right.token), (6, 8))
        names = pointer.FEATURE_NAMES
        self.assertEqual(left.features[names.index("successor_in_context")], 1.0)
        none = pointer.path_pointer(doc, a, [5, 6])
        self.assertFalse(none.found)
        self.assertEqual(none.features, [0.0] * pointer.SLOT_FEATURES)
        # (7, 1) recurs: once in the path, (7 at 7, 1 at 8), then at its end.
        loop = pointer.path_pointer(doc, a, [1, 5, 7, 1])
        self.assertEqual((loop.successor, loop.token), (9, 5))
        self.assertEqual(loop.features[names.index("successor_in_context")], 0.0)
        # Match length counts the matching tokens before the bigram.
        longer = pointer.path_pointer(doc, a, [1, 2, 3, 9, 1])
        self.assertEqual(longer.successor, 5)  # (9, 1) at 3, 4 -> 4 at 5
        self.assertEqual(longer.features[names.index("length_5_plus")], 1.0)
