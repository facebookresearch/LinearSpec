# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Exercise the serving head without SGLang, CUDA or an extension build."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from linear_spec.models.pointer import path_pointer
from linear_spec.runtime.serve import select_head
from linear_spec.runtime.torch_head import TorchPointerLoop, lookup
from linear_spec.speculators_ext.markov import GDNMarkovHead


class TorchHeadTest(unittest.TestCase):
    def test_selector(self):
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "is_bf16_supported", return_value=True) as bf16,
            patch.object(torch.cuda, "get_device_properties") as props,
            patch.object(torch.version, "hip", None),
        ):
            for major, minor, sms in (
                (9, 0, 132),
                (8, 9, 128),
                (12, 0, 170),
                (8, 0, 14),
            ):
                props.return_value = SimpleNamespace(
                    major=major, minor=minor, multi_processor_count=sms
                )
                self.assertEqual(select_head("auto"), "torch")
                with self.assertRaisesRegex(ValueError, "A100"):
                    select_head("persistent")
            props.return_value = SimpleNamespace(
                major=8, minor=0, multi_processor_count=108
            )
            self.assertEqual(select_head("auto"), "persistent")
            self.assertEqual(select_head("torch"), "torch")
            bf16.return_value = False
            with self.assertRaisesRegex(ValueError, "BF16"):
                select_head("torch")

    def test_torch_projection_does_not_use_the_wide_triton_kernel(self):
        from importlib.util import find_spec

        if find_spec("triton") is None or find_spec("transformers") is None:
            self.skipTest("Requires Triton and Transformers for the serving pass")
        from linear_spec.runtime import fast_pass

        head = SimpleNamespace(
            verifier_w=None, verifier_eps=1e-6, lm_w=torch.randn(20, 8)
        )
        h = torch.randn(16, 8)
        with (
            patch.object(fast_pass.fk, "rms_norm", return_value=(h, None)),
            patch.object(fast_pass.fk, "linear_argmax", side_effect=AssertionError),
            patch.object(fast_pass.fk, "linear", side_effect=AssertionError),
        ):
            _, scores, drafts = fast_pass.LiftPass.head_stage(head, h, h, argmax=False)
        self.assertIsNone(drafts)
        torch.testing.assert_close(scores[0], h @ head.lm_w.T)

    def test_lookup_matches_independent_path_scan(self):
        gen = torch.Generator().manual_seed(71)
        values = torch.randn(64, 2, 4, generator=gen)
        pages = torch.randperm(64, generator=gen)
        scores = torch.randn(1, 17, generator=gen)
        for length in (1, 3, 17, 41):
            for doc in (
                [1] * 64,
                [4, 5, 7, 4, 5, 8, 4, 5] * 8,
                torch.randint(0, 4, (64,), generator=gen).tolist(),
            ):
                for slot in range(1, 16):
                    ref = path_pointer(doc, length, doc[length + 1 : length + slot])
                    # Expose invalid page numbers and arbitrary token suffixes:
                    # neither is live past the committed prefix / chosen path.
                    partial = torch.tensor(doc)
                    partial[length + slot :] = doc[length + slot - 1]
                    table = pages.clone()
                    table[length:] = 1000000
                    args = lookup(
                        partial,
                        torch.tensor([length]),
                        slot,
                        16,
                        torch.arange(1, 64),
                        table,
                        values,
                        scores,
                    )
                    self.assertEqual(args.found.item(), ref.found)
                    self.assertEqual(args.ids.item(), max(0, ref.token))
                    torch.testing.assert_close(
                        args.features[0, :-1], torch.tensor(ref.features)
                    )
                    v = (
                        values[pages[ref.successor]]
                        if 0 <= ref.successor < length
                        else torch.zeros(2, 4)
                    )
                    torch.testing.assert_close(args.values[0], v)
                    self.assertEqual(
                        args.features[0, -1].item(),
                        scores[0, ref.token].item() / 16 if ref.found else 0,
                    )

    @torch.inference_mode()
    def test_outside_subset_and_isolated_state(self):
        head = GDNMarkovHead(
            vocab_in=17,
            vocab_out=17,
            hidden=8,
            rank=4,
            num_k_heads=1,
            num_v_heads=2,
            head_k_dim=4,
            head_v_dim=4,
            pointer_kv=(2, 4),
        )
        head.pointer.gate_out.bias.fill_(10)
        state = torch.randn(1, 2, 4, 4)
        history = torch.full((2, 32), 13, dtype=torch.int32)
        history[1, :4] = torch.tensor([2, 3, 11, 2])
        row, length = torch.tensor([1]), torch.tensor([4], dtype=torch.int32)
        pages = torch.arange(32).repeat(2, 1)
        v = torch.randn(32, 2, 4)
        loop = TorchPointerLoop(head, torch.arange(5), history, row, length, pages, v)
        logits = torch.zeros(1, 16, 17)
        logits[:, :, 9] = 2
        h = torch.randn(1, 16, 8)
        snapshots = [x.clone() for x in (history, state, logits)]
        result = loop(h, logits, torch.tensor([3]), state, bucket=32)
        self.assertEqual(result.shape, (1, 15))
        self.assertEqual(result[0, :3].tolist(), [11, 2, 3])
        row.zero_()
        self.assertEqual(
            loop(h, logits, torch.tensor([3]), state, bucket=32)[0, 0].item(), 9
        )
        for before, after in zip(snapshots, (history, state, logits)):
            torch.testing.assert_close(before, after)

    @torch.inference_mode()
    def test_recurrent_read_matches_teacher_forced_block(self):
        torch.manual_seed(5)
        head = GDNMarkovHead(
            vocab_in=17,
            vocab_out=17,
            hidden=8,
            rank=4,
            num_k_heads=1,
            num_v_heads=2,
            head_k_dim=4,
            head_v_dim=4,
        )
        head.out.weight.normal_()
        hidden, state = torch.randn(1, 15, 8), torch.randn(1, 2, 4, 4)
        tokens = torch.randint(0, 17, (1, 15))
        want = head.low_rank(tokens, hidden, state, skip_first=False)
        got = []
        for i in range(15):
            low, state = head.step_low_rank(tokens[:, i], hidden[:, i], state)
            got.append(low)
        torch.testing.assert_close(torch.stack(got, dim=1), want, atol=2e-5, rtol=2e-5)
