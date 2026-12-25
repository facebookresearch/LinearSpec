# Copyright (c) Meta Platforms, Inc. and affiliates.

"""CPU contracts for multimodal prompts, speculative positions and target weights."""

from __future__ import annotations

import base64
import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from types import SimpleNamespace as Namespace
from unittest.mock import Mock, patch

import torch
from safetensors.torch import save_file

from linear_spec.eval.benchmark import request_body
from linear_spec.runtime import checkpoints, multimodal, serve
from linear_spec.runtime.prepare import read_config
from linear_spec.runtime.sglang_gdn import (
    SGLangGDNDrafter,
    _make_worker_class,
    request_deltas,
)

IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"


def _png(gray):
    """Make a one-pixel grayscale PNG without an image library."""

    def chunk(kind, data):
        crc = zlib.crc32(kind + data)
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    header = struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
    png += chunk(b"IDAT", zlib.compress(bytes([0, gray]))) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _jpeg():
    """Make a one-pixel baseline JPEG with a single constant grayscale block."""

    def segment(marker, data):
        return struct.pack(">BBH", 0xFF, marker, len(data) + 2) + data

    table = bytes([1]) + bytes(16)  # One one-bit code for symbol zero.
    jpeg = b"\xff\xd8" + segment(0xDB, bytes([0]) + bytes([1]) * 64)
    jpeg += segment(0xC0, struct.pack(">BHHBBBB", 8, 1, 1, 1, 1, 0x11, 0))
    jpeg += segment(0xC4, b"\x00" + table + b"\x10" + table)
    jpeg += segment(0xDA, bytes([1, 1, 0, 0, 63, 0]))
    jpeg += b"\x3f\xff\xd9"  # Zero DC, end of block, six pad bits, end of image.
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")


def _media(delta):
    return Namespace(mrope_position_delta=torch.tensor([[delta]]))


class PromptTest(unittest.TestCase):
    def test_rendered_and_templated_prompts_keep_image_order(self):
        text = f"Compare {IMAGE} with {IMAGE}."
        images = [_png(0), _jpeg()]
        expected = {
            "text": text,
            "image_data": images.copy(),
            "stream": True,
            "sampling_params": {"temperature": 0, "max_new_tokens": 7},
        }
        row = {"text": text, "image_data": images, "max_new": 7}
        self.assertEqual(request_body(row, 10), expected)
        messages = [{"role": "user", "content": text}]
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = text
        chat = {"conversations": messages, "image_data": images}
        self.assertEqual(request_body(chat, 7, tokenizer, thinking=True), expected)
        tokenizer.apply_chat_template.assert_called_once_with(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )

    def test_images_require_rendered_text_and_an_inline_list(self):
        image = _png(128)
        for text, images in (
            (IMAGE, image),
            (IMAGE, []),
            (IMAGE, [None]),
            (IMAGE * 2, [image, "local.png"]),
            (IMAGE, ["data:image/gif;base64,AA=="]),
        ):
            with self.subTest(images=images), self.assertRaises(ValueError):
                request_body({"text": text, "image_data": images}, 1)
        with self.assertRaises(ValueError):
            request_body({"input_ids": [1, 2], "image_data": [image]}, 1)

    def test_bad_base64_and_mislabeled_images_are_rejected(self):
        png, jpeg = _png(0), _jpeg()
        for image in (
            "data:image/png;base64,",
            "data:image/jpeg;base64,AA==",
            png[:-1],
            png + "!",
            png.replace(",", ", \n"),
            png.replace("image/png", "image/jpeg"),
            jpeg.replace("image/jpeg", "image/png"),
        ):
            with self.subTest(image=image), self.assertRaises(ValueError):
                request_body({"text": IMAGE * 2, "image_data": [png, image]}, 1)

    def test_placeholder_count_is_checked_after_rendering(self):
        image = _png(0)
        for row in (
            {"text": "Describe this.", "image_data": [image]},
            {"text": IMAGE, "image_data": [image, image]},
            {"text": IMAGE * 2, "image_data": [image]},
            {"text": IMAGE},
        ):
            with self.subTest(row=row), self.assertRaises(ValueError):
                request_body(row, 1)
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = "No image marker."
        messages = [{"role": "user", "content": IMAGE}]
        chat = {"conversations": messages, "image_data": [image]}
        with self.assertRaises(ValueError):
            request_body(chat, 1, tokenizer)

    def test_chunked_prompt_sanitizes_media_only_in_pointer_history(self):
        d = SGLangGDNDrafter.__new__(SGLangGDNDrafter)
        d.ptr_loop = Namespace(vocab=16)
        d.tok_hist = torch.tensor([[4, 5, -1, -1], [6, -1, -1, -1]], dtype=torch.int32)
        batch = Namespace(
            req_pool_indices_cpu=torch.tensor([1, 0]),
            input_ids=torch.tensor([-1, 15, 16, 8]),
            prefix_lens=[1, 2],
            extend_lens=[2, 2],
        )
        d.write_prompt(batch)
        self.assertEqual(d.tok_hist.tolist(), [[4, 5, 0, 8], [6, 0, 15, -1]])
        self.assertEqual(batch.input_ids.tolist(), [-1, 15, 16, 8])


class PositionTest(unittest.TestCase):
    def test_verify_offsets_follow_rows_and_explicit_positions_override_defaults(self):
        class ForwardBatch:
            pass

        multimodal._patch_forward_batch_info(Namespace(ForwardBatch=ForwardBatch))
        forward = ForwardBatch()
        forward.seq_lens = torch.tensor([40, 80, 120])
        runner = Namespace(device="cpu")
        batch = Namespace(
            spec_info=Namespace(positions=torch.tensor([40, 41, 80, 81, 120, 121])),
            multimodal_inputs=[_media(-7), None, _media(-2)],
        )

        def check(expected, positions=None):
            forward.compute_spec_mrope_positions(runner, batch, positions)
            torch.testing.assert_close(
                forward.mrope_positions, torch.tensor([expected] * 3)
            )

        # Only host pinning needs an accelerator. Keep the real tensor arithmetic.
        with (
            patch.object(multimodal, "_DELTAS", {}) as cache,
            patch.object(torch.Tensor, "pin_memory", lambda tensor: tensor),
        ):
            check([33, 34, 80, 81, 118, 119])
            override = torch.tensor([[52, 54], [87, 90], [131, 132]], dtype=torch.int32)
            check([45, 47, 87, 90, 129, 130], override)
            self.assertEqual(len(cache), 1)
            batch.multimodal_inputs.reverse()
            check([38, 39, 80, 81, 113, 114])
            batch.multimodal_inputs[0].mrope_position_delta.fill_(-9)
            check([31, 32, 80, 81, 113, 114])
            batch.multimodal_inputs = [None] * 3
            check([40, 41, 80, 81, 120, 121])
            batch._linear_spec_offsets = (-7, 0, -2)
            batch.multimodal_inputs = None
            check([33, 34, 80, 81, 118, 119])
            batch._linear_spec_offsets = (-7,)
            with self.assertRaisesRegex(ValueError, "verification batch"):
                check([])

    def test_missing_image_offset_without_cache_is_not_text(self):
        media = Namespace(mrope_position_delta=None)
        req = Namespace(rid="img")
        batch = Namespace(reqs=[req], multimodal_inputs=[media])
        with self.assertRaisesRegex(ValueError, "Missing M-RoPE"):
            request_deltas(batch, {})
        req.multimodal_inputs = _media(-11)
        self.assertEqual(request_deltas(batch, {})[0], [-11])

    def test_request_cache_survives_missing_metadata_but_drops_departed_ids(self):
        a, b, c = (Namespace(rid=name) for name in "abc")
        batch = Namespace(reqs=[a, b], multimodal_inputs=[_media(-8), _media(-3)])
        offsets, cache = request_deltas(batch, {})
        self.assertEqual(offsets, [-8, -3])
        batch.reqs, batch.multimodal_inputs = [b, c], None
        offsets, cache = request_deltas(batch, cache)
        self.assertEqual((offsets, cache), ([-3, 0], {"b": -3, "c": 0}))
        batch.reqs = [Namespace(rid="a"), b]
        batch.multimodal_inputs = [_media(-19), None]
        offsets, cache = request_deltas(batch, cache)
        self.assertEqual((offsets, cache), ([-19, -3], {"a": -19, "b": -3}))
        batch.reqs, batch.multimodal_inputs = [], None
        self.assertEqual(request_deltas(batch, cache), ([], {}))

    def test_fresh_delta_overrides_cache_and_missing_delta_keeps_it(self):
        batch = Namespace(reqs=[Namespace(rid="same")], multimodal_inputs=None)
        cache = {"same": -9}
        for media, expected in (
            (_media(-3), -3),
            (None, -3),
            (Namespace(mrope_position_delta=None), -3),
            (_media(0), 0),
            (_media(-5), -5),
        ):
            batch.multimodal_inputs = [media]
            offsets, cache = request_deltas(batch, cache)
            self.assertEqual(offsets, [expected])
            self.assertEqual(cache, {"same": expected})

    def test_prefill_resets_reused_id_but_not_continuing_or_unrelated_requests(self):
        # Import the worker against just the prefill protocol, not a live runtime.
        api = Namespace(CaptureHiddenMode=Namespace(NULL=None))
        module = Namespace(dflash_worker_v2=api)
        with patch.dict("sys.modules", {"sglang.srt.speculative": module}):
            worker_cls = _make_worker_class(object)
        worker = worker_cls.__new__(worker_cls)
        worker._validate_phase1_sampling_support = Mock()
        worker._make_next_draft_input_prefill = Mock()
        worker._ls = Namespace(mrope=True, paged=None, write_prompt=Mock())
        worker.target_worker = Mock()
        worker.target_worker.forward_batch_generation.return_value = Namespace(
            next_token_ids=torch.tensor([1, 2, 3]), logits_output=None
        )
        worker._ls_deltas = {"reuse": -9, "chunk": -4, "other": -1, "image": -8}
        batch = Namespace(
            forward_mode=Namespace(is_extend=lambda: True, is_idle=lambda: False),
            reqs=[Namespace(rid=k) for k in ("reuse", "chunk", "image")],
            prefix_lens=[0, 16, 0],
            seq_lens=torch.tensor([8, 24, 8]),
            multimodal_inputs=[None, None, _media(-2)],
        )
        worker.forward_batch_generation(batch)
        decode = Namespace(
            reqs=[Namespace(rid="other"), *batch.reqs], multimodal_inputs=None
        )
        self.assertEqual(worker._mrope_deltas(decode), [-1, 0, -4, -2])

    def test_draft_replay_resets_the_offset_for_text(self):
        d = SGLangGDNDrafter.__new__(SGLangGDNDrafter)
        d.mrope = True
        d.t32 = torch.zeros(1, dtype=torch.int32)
        d.anchor, d.ridx, d.midx, d.mdelta = (
            torch.zeros(1, dtype=torch.long) for _ in range(4)
        )
        d.gdn_layers, d.hist = [], {}
        d.arange = torch.arange(16)
        d.pos = torch.empty_like(d.arange)
        # Expose the gathered positions in place of the graph's token predictions.
        d.run = lambda upper: d.gather()
        d.out = d.pos[1:]
        out = torch.empty(2, 15, dtype=torch.long)
        args = {
            "prefix_lens": torch.tensor([131072, 32], dtype=torch.int32),
            "bonus": torch.tensor([4, 5]),
            "req_pool_indices": torch.tensor([1, 0]),
            "mamba_indices": torch.tensor([0, 1]),
            "t_upper": [131072, 32],
            "out": out,
        }
        slots = torch.arange(1, 16)
        d.draft(**args, deltas=[-31, -7])
        torch.testing.assert_close(out[0], 131072 - 31 + slots)
        torch.testing.assert_close(out[1], 32 - 7 + slots)
        d.draft(**args)
        torch.testing.assert_close(out[0], 131072 + slots)
        torch.testing.assert_close(out[1], 32 + slots)

    def test_lift_reads_physical_previous_token_but_unrotates_at_logical_position(self):
        d = SGLangGDNDrafter.__new__(SGLangGDNDrafter)
        d.t32, d.mdelta = torch.tensor([6], dtype=torch.int32), torch.tensor([-3])
        d.anchor, d.ridx = torch.tensor([1]), torch.tensor([1])
        # Only request 1, column T - 1, maps to the populated KV page.
        table = torch.zeros(2, 8, dtype=torch.int32)
        table[1, 5] = 2
        d.r2t_flat, d.r2t_w = table.flatten(), table.shape[1]
        d.fast = Namespace(
            kv=[27, 31], conv=[], lift_kv=lambda anchor, parts, conv: parts
        )
        d.inv_freq = torch.linspace(0.01, 1, 32)
        key = torch.linspace(-1, 1, 4 * 256).reshape(4, 256)
        for enabled, position in ((True, 2), (False, 5)):
            with self.subTest(mrope=enabled):
                d.mrope = enabled
                # Independent forward rotation of the first 64 channels per KV head.
                z = torch.complex(key[:, :32], key[:, 32:64])
                rotated = z * torch.polar(torch.ones(32), position * d.inv_freq)
                post = torch.cat([rotated.real, rotated.imag, key[:, 64:]], dim=1)
                d.lift_kv = {}
                expected = []
                for layer, sign in ((27, 1), (31, -1)):
                    k = torch.zeros(3, 4, 256)
                    v = torch.zeros_like(k)
                    k[2], v[2] = sign * post, layer
                    d.lift_kv[layer] = k, v
                    expected.append(sign * key.reshape(1, -1))
                    expected.append(torch.full((1, 1024), float(layer)))
                torch.testing.assert_close(d.lift_rows(), expected)


class MediaLifetimeTest(unittest.TestCase):
    def test_release_after_publish_even_on_error(self):
        events = []

        class Media:
            def release_features(self):
                events.append("release")

        class Processor:
            def process_batch_result_decode(self, batch, result):
                batch.release_features()
                events.append("publish")
                if result is None:
                    raise RuntimeError("publish failed")
                return result

        multimodal._patch_schedule_batch(Namespace(MultimodalInputs=Media))
        module = Namespace(__name__=__name__, Processor=Processor)
        multimodal._patch_batch_result_processor(module)
        decode = Processor().process_batch_result_decode
        with patch.object(multimodal, "_DEFER", {"on": False, "list": []}):
            self.assertEqual(decode(Media(), 42), 42)
            with self.assertRaisesRegex(RuntimeError, "publish failed"):
                decode(Media(), None)
            Media().release_features()
        self.assertEqual(events, ["publish", "release"] * 2 + ["release"])


class MultimodalTargetTest(unittest.TestCase):
    def test_4b_and_9b_launch_plans_require_matching_width_despite_equal_depth(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def model(name, **config):
                path = root / name
                path.mkdir()
                (path / "config.json").write_text(json.dumps(config))
                # Only the token rank needs real tensor contents for a dry run.
                save_file({}, path / "model.safetensors")
                return str(path)

            def plan(*argv):
                _, env = serve.server_config(serve.parser().parse_args(argv))
                return env

            rank = root / "rank.safetensors"
            save_file({"token_rank": torch.arange(65536)}, rank)
            drafts = {}
            for width in (2560, 4096):
                drafts[width] = model(
                    f"draft-{width}",
                    top_layers=[28, 29, 30, 31],
                    markov_pointer=True,
                    transformer_layer_config={"hidden_size": width},
                )
            for width, other in ((2560, 4096), (4096, 2560)):
                with self.subTest(width=width):
                    text = {
                        "model_type": "qwen3_5_text",
                        "hidden_size": width,
                        "num_hidden_layers": 32,
                        "vocab_size": 248320,
                    }
                    target = model(f"target-{width}", text_config=text)
                    stub = model(
                        f"stub-{width}", **text, dflash_config={"block_size": 16}
                    )
                    base = ["--multimodal", "--target", target, "--method"]
                    env = plan(*base, "dflash", "--draft", stub)
                    self.assertEqual(env["LINEAR_SPEC_MULTIMODAL"], "1")
                    self.assertEqual(env["LINEAR_SPEC_MROPE"], "0")
                    args = [*base, "linearspec", "--stub", stub]
                    args.extend(["--token-rank", str(rank)])
                    env = plan(*args, "--draft", drafts[width])
                    self.assertEqual(env["LINEAR_SPEC_MROPE"], "1")
                    with self.assertRaisesRegex(ValueError, "hidden widths differ"):
                        plan(*args, "--draft", drafts[other])

    def test_nested_4b_tied_and_9b_untied_verifier(self):
        # Keep the actual decoder widths but use a two-token synthetic vocabulary.
        for width, tied in ((2560, True), (4096, False)):
            with self.subTest(width=width), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                config = {
                    "hidden_size": width,
                    "vocab_size": 2,
                    "rms_norm_eps": 1e-6,
                    "tie_word_embeddings": tied,
                }
                (root / "config.json").write_text(json.dumps({"text_config": config}))
                text = Namespace(**read_config(root))
                emb = torch.ones(2, width, dtype=torch.bfloat16)
                norm = torch.full((width,), 0.5, dtype=torch.bfloat16)
                weights = {
                    "model.language_model.embed_tokens.weight": emb,
                    "model.language_model.norm.weight": norm,
                }
                if not tied:
                    weights["lm_head.weight"] = -emb
                save_file(weights, root / "model.safetensors")
                model = torch.nn.Module()
                checkpoints._verifier(model, tmp, text)
                head = model.verifier_lm_head.weight
                self.assertEqual(head is model.embed_tokens.weight, tied)
                torch.testing.assert_close(model.embed_tokens.weight, emb)
                torch.testing.assert_close(model.verifier_norm.weight, norm)
                torch.testing.assert_close(head, emb if tied else -emb)
