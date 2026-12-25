# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Exercise real draft, verifier and tokenizer checkpoints on synthetic CPU data."""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import torch

from linear_spec.runtime import reference


class ReferenceContractTest(unittest.TestCase):
    def test_auto_requires_native_bf16(self):
        with (
            patch.object(torch.cuda, "is_available") as available,
            patch.object(torch.cuda, "is_bf16_supported") as native,
        ):
            self.assertEqual(reference.resolve_device("cpu"), "cpu")
            available.assert_not_called()
            available.return_value = False
            self.assertEqual(reference.resolve_device("auto"), "cpu")
            native.assert_not_called()
            available.return_value = True
            native.return_value = False
            self.assertEqual(reference.resolve_device("auto"), "cpu")
            native.assert_called_once_with(including_emulation=False)
            with self.assertRaisesRegex(ValueError, "BF16"):
                reference.resolve_device("cuda")
            native.return_value = True
            self.assertEqual(reference.resolve_device("auto"), "cuda")
            self.assertEqual(reference.resolve_device("cuda"), "cuda")

    def test_cli_rejects_ablation_configs_before_loading_weights(self):
        root = Path(__file__).resolve().parents[2]
        recipes = root / "configs/e3/ablations.json"
        arms = json.loads(recipes.read_text())["arms"]
        with tempfile.TemporaryDirectory() as tmp:
            args = ["--target", tmp, "--draft", tmp, "--prompt", "test"]
            for arm, missing in (
                ("inherited-lift-4b", "GDN Markov head"),
                ("inherited-gdn-4b", "bigram pointer"),
                ("dflash-4b", "baseline"),
            ):
                with self.subTest(arm=arm):
                    config = arms[arm]["options"]
                    (Path(tmp) / "config.json").write_text(json.dumps(config))
                    with (
                        patch.object(reference, "load_target") as load,
                        redirect_stderr(StringIO()) as stderr,
                        self.assertRaises(SystemExit) as error,
                    ):
                        reference.main([*args, "--device", "cpu"])
                    load.assert_not_called()
                    self.assertEqual(error.exception.code, 2)
                    self.assertIn(missing, stderr.getvalue())

    def test_first_mismatch_reports_ids_and_missing_tails(self):
        self.assertIsNone(reference._first_mismatch([], []))
        self.assertIsNone(reference._first_mismatch([5, 0], [5, 0]))
        for speculative, greedy, actual, expected in (
            ([5, 0, 3], [5, 2, 4], 0, 2),
            ([5], [5, 0], None, 0),
            ([5, 0], [5], 0, None),
        ):
            self.assertEqual(
                reference._first_mismatch(speculative, greedy),
                {"index": 1, "speculative_id": actual, "greedy_id": expected},
            )


def _make_models(root: Path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import (
        PreTrainedTokenizerFast,
        Qwen3_5ForCausalLM,
        Qwen3_5TextConfig,
    )

    from linear_spec.speculators_ext.config_builder import build_config
    from linear_spec.speculators_ext.model import LinearSpecDraftModel

    config = Qwen3_5TextConfig(
        num_hidden_layers=8,
        hidden_size=32,
        intermediate_size=64,
        vocab_size=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        max_position_embeddings=256,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "mrope_section": [2, 1, 1],
            "partial_rotary_factor": 0.5,
        },
        tie_word_embeddings=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    target = Qwen3_5ForCausalLM(config).eval()
    # Give the residual stream a strong, predictable 3 -> 4 -> 5 -> 3 cycle.
    # The attention, recurrent and MLP layers retain their random weights.
    eye = torch.eye(32)
    target.model.embed_tokens.weight.copy_(eye)
    target.lm_head.weight.copy_(eye)
    target.lm_head.weight[[4, 5, 3]] = eye[[3, 4, 5]]
    directory = root / "target"
    target.save_pretrained(directory)
    tokenizer = Tokenizer(WordLevel({str(i): i for i in range(32)}, unk_token="0"))
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="0", eos_token="2"
    ).save_pretrained(directory)

    cfg = build_config(
        str(directory),
        [3, 4, 5, 6, 7],
        [],
        [],
        0,
        block_size=6,
        mask_token_id=31,
        draft_attn_impl="eager",
        top_layers=[4, 5, 6, 7],
        top_feature_at=[4],
        top_lift_kv=[3, 7],
        top_lift_conv=[4, 5, 6],
        top_lift_rank=8,
        markov_head="gdn",
        markov_rank=8,
        markov_state_layer=6,
        markov_pointer=True,
        markov_pointer_layer=7,
    )
    draft = LinearSpecDraftModel(cfg)
    draft.load_verifier_weights()
    draft.top_lift_dec.weight.normal_(std=0.1)
    draft.markov.out.weight.normal_(std=0.1)
    draft.markov.pointer.value.weight.normal_(std=0.1)
    draft.top[-1].lag_o.weight.normal_(std=0.1)
    # Make pointer hits decisive, including hits inside the proposed path.
    draft.markov.pointer.gate_out.bias.fill_(10)
    draft.markov.pointer.scale.fill_(100)
    draft.save_draft(root / "draft")
    return target, LinearSpecDraftModel.from_pretrained(
        root / "draft", verifier=str(directory)
    )


@unittest.skipUnless(
    find_spec("speculators") and find_spec("transformers"),
    "The reference decoder requires the training environment",
)
class ReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

        # Other tests may have imported CUDA extensions before this class ran.
        for name in ("torch_chunk_gated_delta_rule", "causal_conv1d_fn"):
            cls.enterClassContext(
                patch.object(qwen, name, inspect.unwrap(getattr(qwen, name)))
            )
        cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(23)
            cls.target, cls.draft = _make_models(cls.root)
            reference._prepare_draft(cls.target, cls.draft)

    @torch.inference_mode()
    def plain(self, prompt, limit, eos=()):
        ids = []
        for _ in range(limit):
            logits = self.target(
                input_ids=torch.tensor([prompt + ids]), use_cache=False
            ).logits
            token = logits[0, -1].argmax().item()
            ids.append(token)
            if token in eos:
                break
        return ids

    def generate_with_trace(self, prompt, limit, eos=()):
        calls = []

        def record(module, args, kwargs):
            calls.append(kwargs["input_ids"][0].tolist())

        with self.target.register_forward_pre_hook(record, with_kwargs=True):
            result = reference.generate(
                self.target, self.draft, prompt, max_new=limit, eos_token_id=eos
            )
        self.assertEqual(len(calls), 1 + result.verify_ct)
        self.assertEqual(result.output_ids, self.plain(prompt, limit, eos))
        return result, calls

    def test_generate_rejects_ablations_before_prefill(self):
        from linear_spec.speculators_ext.model import LinearSpecDraftModel

        # Even a one-token request must fail before the first target pass.
        cases = (("none", "GDN Markov head"), ("gdn", "bigram pointer"))
        for head, missing in cases:
            with self.subTest(head=head):
                config = self.draft.config.model_copy(deep=True)
                config.markov_head = head
                config.markov_pointer = False
                draft = LinearSpecDraftModel(config).eval()
                with (
                    patch.object(self.target, "forward") as prefill,
                    self.assertRaisesRegex(ValueError, missing),
                ):
                    reference.generate(self.target, draft, [3], max_new=1)
                prefill.assert_not_called()

    def test_full_acceptance_bonus_and_short_tail(self):
        prompt = [3, 4, 5, 3, 4]
        result, calls = self.generate_with_trace(prompt, 10)
        # Prefill, five matches plus a bonus, then three matches at the limit.
        expected = [5, 3, 4] * 3 + [5]
        self.assertEqual(result, reference.Generation(expected, 8, 8, 2))
        self.assertEqual(calls, [prompt, prompt + expected[:6], prompt + expected])

    def test_reject_suffix_and_recover(self):
        # Prefill gives 5. The first pointer follows 4,5 -> 3 (correct), then
        # 5,3 -> 8 (incorrect EOS). Only 3 and the target's 4 may be committed.
        prompt = [3, 4, 5, 3, 8, 3, 4]
        result, calls = self.generate_with_trace(prompt, 9, eos=[8, 2])
        self.assertEqual(calls[1], prompt + [5, 3, 8])
        self.assertEqual(calls[2][: len(prompt) + 3], prompt + [5, 3, 4])
        self.assertLess(result.accepted, result.proposed)

    @torch.inference_mode()
    def test_markov_and_pointer_follow_own_proposals(self):
        prefix = [3, 4, 5, 3, 4, 5]
        _, context = reference._target_pass(
            self.target, prefix[:-1], self.draft.target_layer_ids, 1
        )
        head = self.draft.markov
        with (
            patch.object(head, "step_low_rank", wraps=head.step_low_rank) as reads,
            patch.object(
                head.pointer, "forward", wraps=head.pointer.forward
            ) as pointers,
        ):
            path = reference._propose(self.draft, prefix, context, 5, set())
        self.assertEqual(path, [3, 4, 5, 3, 4])
        self.assertEqual(reads.call_count, len(path))
        self.assertEqual(pointers.call_count, len(path))
        previous = [call.args[0].item() for call in reads.call_args_list]
        self.assertEqual(previous, [prefix[-1], *path[:-1]])
        for j, call in enumerate(pointers.call_args_list, 1):
            pointer = call.args[-1]
            self.assertEqual(pointer.ids.item(), path[j - 1])
            # The third successor is the anchor; later ones are draft tokens.
            self.assertEqual(bool(pointer.values.abs().sum()), j < 3)

    @torch.inference_mode()
    def test_slot_logits_match_training_on_completed_path(self):
        from linear_spec.eval.evaluate import fixed_anchors

        # Cross a 64-row GDN scan boundary. No continuation is available yet.
        prompt = list(range(6, 26)) * 3 + [3, 4, 5, 3, 4]
        layers = self.draft.target_layer_ids
        anchor, context = reference._target_pass(self.target, prompt, layers, 1)
        scores = []
        score_slot = reference._score_slot

        def record(*args):
            logits = score_slot(*args)
            scores.append(logits)
            return logits

        with patch.object(reference, "_score_slot", record):
            path = reference._propose(self.draft, prompt + anchor, context, 5, set())

        # Only now give the training forward the complete path and a suffix.
        # True block captures must not affect any of the proposal logits.
        ids = torch.tensor([prompt + anchor + path + [11, 17, 23]])
        states = self.target(
            input_ids=ids, use_cache=False, output_hidden_states=True
        ).hidden_states
        with fixed_anchors(torch.tensor([len(prompt)])):
            _, logits, *_ = self.draft._backbone_forward(
                hidden_states=torch.cat([states[i] for i in layers], dim=-1),
                input_ids=ids,
                loss_mask=torch.ones_like(ids),
                document_ids=torch.zeros_like(ids),
                verifier_last_hidden_states=None,
                target_ids=torch.zeros_like(ids),
                max_anchors=1,
            )
        torch.testing.assert_close(
            torch.cat(scores), logits[0, 1:], rtol=1e-4, atol=1e-5
        )

    def test_stopping_and_lengths(self):
        for prompt, limit, eos, accepted in (
            ([3], 0, [], 0),
            ([3], 1, [], 0),
            ([3], 7, [4], 0),  # EOS at prefill
            ([3, 4, 5, 3, 4], 8, [2, 3], 1),  # accepted EOS
            ([3, 4, 5, 3, 8, 3, 4], 8, [4], 1),  # correction EOS
            ([4, 5, 8, 4], 2, [], 0),  # immediate mismatch at the length limit
        ):
            with self.subTest(prompt=prompt, limit=limit, eos=eos):
                result = reference.generate(
                    self.target, self.draft, prompt, max_new=limit, eos_token_id=eos
                )
                self.assertEqual(result.output_ids, self.plain(prompt, limit, eos))
                self.assertEqual(result.accepted, accepted)
                if len(result.output_ids) <= 1:
                    self.assertEqual(result.verify_ct, 0)
        for prompt, limit in (([], 1), ([3], -1)):
            with self.assertRaises(ValueError):
                reference.generate(self.target, self.draft, prompt, max_new=limit)

    def test_shared_tables_and_bounded_projections(self):
        draft = self.draft
        self.assertIs(
            draft.embed_tokens.weight, self.target.get_input_embeddings().weight
        )
        self.assertIs(
            draft.verifier_lm_head.weight, self.target.get_output_embeddings().weight
        )
        self.assertIs(draft.lm_head.weight, draft.verifier_lm_head.weight)
        self.assertFalse(draft.config.fla_scan)
        base = draft.verifier_lm_head
        bias = draft.markov.bias
        with (
            patch.object(base, "forward", wraps=base.forward) as project,
            patch.object(bias, "forward", wraps=bias.forward) as correct,
        ):
            result = reference.generate(self.target, draft, [3, 4, 5, 3, 4], max_new=10)
        self.assertEqual(
            [call.args[0].size(1) for call in project.call_args_list], [5, 3]
        )
        self.assertEqual(correct.call_count, result.proposed)
        for call in correct.call_args_list:
            self.assertEqual(call.args[0].shape, (1, bias.in_features))

    def cli_args(self):
        return [
            "--target",
            str(self.root / "target"),
            "--draft",
            str(self.root / "draft"),
            "--prompt",
            "3 4 5 3 4",
            "--max-new",
            "10",
        ]

    def test_mismatch_keeps_speculative_ids_and_exits_nonzero(self):
        # Simulate a target whose single-row decision diverges at completion 1.
        with (
            patch.object(reference, "_torch_only", nullcontext),
            patch.object(reference, "load_target", return_value=self.target),
            patch.object(reference, "_plain_greedy", return_value=[5, 2]),
            redirect_stdout(StringIO()) as stdout,
            self.assertRaises(SystemExit) as failed,
        ):
            reference.main([*self.cli_args(), "--device", "cpu", "--check-greedy"])
        self.assertEqual(failed.exception.code, 1)
        record = json.loads(stdout.getvalue())
        self.assertEqual(record["output_ids"], [5, 3, 4] * 3 + [5])
        self.assertFalse(record["greedy_match"])
        self.assertEqual(
            record["first_mismatch"], {"index": 1, "speculative_id": 3, "greedy_id": 2}
        )

    def test_offline_cli(self):
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "linear_spec.runtime.reference",
                *self.cli_args(),
                "--check-greedy",
            ],
            env=dict(
                os.environ,
                HF_HUB_OFFLINE="1",
                CUDA_VISIBLE_DEVICES="",
                OMP_NUM_THREADS="1",
            ),
            check=True,
            stdout=subprocess.PIPE,
            text=True,
            timeout=120,
        )
        record = json.loads(proc.stdout)
        self.assertEqual(record["device"], "cpu")
        self.assertTrue(record["greedy_match"])
        self.assertNotIn("first_mismatch", record)
        expected = self.plain([3, 4, 5, 3, 4], 10)
        self.assertEqual(record["output_ids"], expected)
        self.assertEqual(record["text"], " ".join(map(str, expected)))
        self.assertEqual(record["accepted"], 8)
        self.assertEqual(record["verify_ct"], 2)
