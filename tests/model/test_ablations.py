# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Real draft updates and offline counterfactuals using only tiny local captures."""

import json
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file, save_file

if find_spec("speculators") is None:
    pytest.skip("Requires the training environment", allow_module_level=True)

from transformers import Qwen3_5Config, Qwen3_5TextConfig

from linear_spec.eval import ablate
from linear_spec.eval.evaluate import fixed_anchors, read_capture
from linear_spec.models.target_top import lagged_read
from linear_spec.speculators_ext.arms import config_for_arm
from linear_spec.speculators_ext.model import LinearSpecDraftModel, OfflineReads
from linear_spec.speculators_ext.paper_loss import paper_version
from linear_spec.speculators_ext.train import optimizer_for


RECIPES = Path(__file__).resolve().parents[2] / "configs/e3/ablations.json"
FULL = "linearspec-4b"
COUNTS = {
    "dflash-4b": 634425856,
    "inherited-lift-4b": 464775744,
    "inherited-gdn-4b": 616213120,
    FULL: 617066882,
    "random-readout-4b": 617066882,
    "dflash-gdn-4b": 785863232,
    "no-successor-4b": 611823746,
}


def test_paper_geometry_without_allocating_weights(tmp_path):
    Qwen3_5TextConfig(
        hidden_size=2560,
        intermediate_size=9216,
        num_hidden_layers=32,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=256,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        vocab_size=248320,
        tie_word_embeddings=True,
    ).save_pretrained(tmp_path)
    lift = tmp_path / "lift.pt"
    lift.touch()
    for name, expected in COUNTS.items():
        kwargs = {
            "mask_token_id": 0,
            "lift_init": None if name.startswith("dflash") else lift,
            "device": "cpu",
        }
        config = config_for_arm(str(tmp_path), RECIPES, name, **kwargs)
        if name in (FULL, "dflash-4b"):
            original = config_for_arm(
                str(tmp_path), RECIPES.with_name("arms.json"), name, **kwargs
            )
            assert config.model_dump() == original.model_dump()
        assert paper_version(config) == ("v2" if config.markov_pointer else None)
        config.top_lift_init = None
        with torch.device("meta"):
            model = LinearSpecDraftModel(config)
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) == expected
    Qwen3_5TextConfig(hidden_size=4096, num_hidden_layers=32).save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="hidden_size=2560"):
        config_for_arm(str(tmp_path), RECIPES, "inherited-lift-4b", lift_init=lift)


@pytest.fixture
def tiny(tmp_path, verifier):
    # Scale only geometry to the 24-layer fixture. Keep the architecture flags.
    manifest = json.loads(RECIPES.read_text())
    manifest["required_hidden_size"] = 32
    for recipe in manifest["arms"].values():
        options = recipe["options"]
        if recipe["num_layers"]:
            recipe["capture_ids"] = [2, 5, 8, 11, 13, 16, 19, 22]
            options.update(num_attention_heads=2, num_key_value_heads=1, head_dim=16)
        else:
            recipe["capture_ids"] = [19, 20, 21, 22, 23]
            for key in ("top_layers", "top_lift_kv", "top_lift_conv", "top_feature_at"):
                options[key] = [i - 8 for i in options[key]]
            options.update(top_lift_rank=8, markov_pointer_layer=23)
        if options.get("markov_head") == "gdn":
            options.update(markov_state_layer=22, markov_rank=8)
    arms = tmp_path / "arms.json"
    arms.write_text(json.dumps(manifest))
    lift = tmp_path / "lift.pt"
    torch.manual_seed(9)
    torch.save(
        {
            "features": [
                "emb",
                "k19",
                "v19",
                "k23",
                "v23",
                "conv20",
                "conv21",
                "conv22",
            ],
            "E": torch.randn(192, 8) / 192**0.5,
            "D": torch.randn(8, 512) / 8**0.5,
            "c": torch.randn(512),
            "mx": torch.zeros(192),
            "sx": torch.ones(192),
        },
        lift,
    )

    def make(name=FULL):
        config = config_for_arm(
            str(verifier[0]),
            arms,
            name,
            device="cpu",
            mask_token_id=63,
            lift_init=None if name.startswith("dflash") else lift,
        )
        torch.manual_seed(22)
        model = LinearSpecDraftModel(config)
        model.load_verifier_weights()
        return model.eval()

    return make


@pytest.mark.parametrize("name", COUNTS)
def test_independent_train_and_restore(name, tiny, tmp_path, verifier):
    model = tiny(name).train()
    model.gradient_checkpointing_enable()
    optimizer = optimizer_for(model, 0.001)
    _, ids, labels, states = verifier
    batch = {
        "hidden_states": torch.cat([states[i] for i in model.target_layer_ids], dim=-1),
        "input_ids": ids,
        "target_ids": labels,
        "loss_mask": torch.ones_like(ids),
        "document_ids": torch.zeros_like(ids),
        "max_anchors": 2,
    }
    anchors = torch.tensor([8, 17])
    with fixed_anchors(anchors):
        _, loss, metrics = model(**batch, ce_rows=7)
    assert torch.isfinite(loss) and metrics["full_acc_total"] == 30
    loss.backward()
    for key, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and p.grad.isfinite().all(), key
        else:
            assert p.grad is None, key
    if model.top:
        assert model.top_lift_enc.weight.grad.norm() > 0
        assert not model.top[-1].layer.self_attn.k_proj.weight.requires_grad
        assert hasattr(model.top[-1], "lag_o") == (name != "no-successor-4b")
    if name in ("dflash-4b", "inherited-lift-4b"):
        assert model.markov is None
    else:
        assert model.markov.out.weight.grad.norm() > 0
        assert (model.markov.pointer is None) == (
            name in ("inherited-gdn-4b", "dflash-gdn-4b")
        )
    if name == "dflash-gdn-4b":
        assert model._state_layers() == [22] and not model.top
    optimizer.step()
    model.eval().save_draft(tmp_path / "trained")
    restored = LinearSpecDraftModel.from_pretrained(
        tmp_path / "trained", verifier=str(verifier[0])
    )
    assert restored.config.top_reinit == (name == "random-readout-4b")
    with torch.no_grad(), fixed_anchors(anchors):
        before = model._backbone_forward(**batch, verifier_last_hidden_states=None)
        after = restored._backbone_forward(**batch, verifier_last_hidden_states=None)
    torch.testing.assert_close(before[1], after[1])
    assert torch.equal(after[2][0, 1:16], labels[0, 8:23])


def test_random_readout_keeps_writers_lift_and_frozen_kv(tiny):
    full, reset = tiny(), tiny("random-readout-4b")
    low_lr = dict(reset._low_lr_parameters())
    for i in range(3):
        a, b = full.top[i].layer.mixer, reset.top[i].layer.mixer
        for x, y in (
            (a.in_proj_qkv.weight, b.in_proj_qkv.weight),
            (a.conv1d, b.conv1d),
        ):
            assert not torch.equal(x[:8], y[:8])
            assert torch.equal(x[8:], y[8:])
        assert torch.equal(a.in_proj_a.weight, b.in_proj_a.weight)
        assert f"top.{i}.layer.mixer.in_proj_a.weight" in low_lr
        assert f"top.{i}.layer.mixer.in_proj_qkv.weight" not in low_lr
    left, right = (m.top[-1].layer.self_attn for m in (full, reset))
    assert not torch.equal(left.q_proj.weight, right.q_proj.weight)
    assert torch.equal(left.k_proj.weight, right.k_proj.weight)
    assert torch.equal(left.v_proj.weight, right.v_proj.weight)
    assert torch.equal(full.top_lift_dec.weight, reset.top_lift_dec.weight)
    assert torch.equal(full.markov.token.weight, reset.markov.token.weight)


@torch.no_grad()
def test_pointer_and_recurrent_paths(tiny, captures):
    model = tiny()
    batch = read_capture(captures / "hs_0.safetensors", model.target_layer_ids)
    a = torch.tensor([9, 17])
    own = model.target_bundles(batch["hidden_states"], batch["document_ids"], a)
    zero = ablate._recurrent(own)
    for m in own:
        assert own[m].states.any() and not zero[m].states.any()
        assert zero[m].conv_history is own[m].conv_history
    # Exercise nonzero reads, not the training initialization's zero output map.
    model.markov.out.weight.normal_(std=0.1)
    model.markov.pointer.value.weight.normal_(std=0.1)
    with fixed_anchors(a):
        original = model._backbone_forward(**batch, max_anchors=2)
    active = model._backbone_forward(**batch, reads=OfflineReads(a, own, True))
    torch.testing.assert_close(original[1], active[1])
    with patch.object(model, "_pointer_inputs", side_effect=AssertionError):
        off = model._backbone_forward(**batch, reads=OfflineReads(a, own, False))
    assert not torch.equal(off[1], active[1])
    assert not model.markov.pointer.closed
    with patch.object(
        model.markov, "initial_state", wraps=model.markov.initial_state
    ) as initial:
        changed = model._backbone_forward(**batch, reads=OfflineReads(a, zero, True))
        assert initial.call_args.args[0] is zero[22].states
    assert not torch.equal(active[0], changed[0])
    assert torch.equal(active[2], changed[2])
    with pytest.raises(ValueError, match="eval mode"):
        model.train()._backbone_forward(**batch, reads=OfflineReads(a, zero, False))


@torch.no_grad()
def test_window_includes_successor_search_and_preserves_rotary_positions(tiny):
    # The strongest match is one row outside the window. Top-k must be chosen
    # again, not filtered after selection. The boundary moves with the anchor.
    t = 4116
    a = torch.tensor([4097, 4098])
    k = torch.zeros(1, t, 1)
    k[0, :3, 0] = torch.tensor([13, 12, 11])
    v = torch.arange(t).reshape(1, t, 1).float()
    docs = torch.zeros(t, dtype=torch.long)
    out = lagged_read(torch.ones(2, 1, 1), k, v, a, docs, 2, 1, 1.0, window=4096)
    assert out[:, :, 0, 0].tolist() == [[1, 2], [2, 3]]
    attn = tiny().top[-1]
    attn.lag_o.weight.normal_(std=0.1)
    context, x = torch.randn(t, 32), torch.randn(2, 16, 32)
    pos, slots = torch.arange(t), a[:, None] + torch.arange(16)
    actual = attn(x, context, a, docs, pos, slots, read_window=4096)
    for i, start in enumerate((1, 2)):
        expected = attn(
            x[i : i + 1],
            context[start:],
            a[i : i + 1] - start,
            docs[start:],
            pos[start:],
            slots[i : i + 1],
        )
        torch.testing.assert_close(actual[i], expected[0], rtol=1e-4, atol=1e-5)


@torch.no_grad()
def test_compact_image_kv_and_lag(tiny, tmp_path, captures):
    config = Qwen3_5Config(image_token_id=41, vision_config={"spatial_merge_size": 2})
    config.save_pretrained(tmp_path / "vision")
    data = load_file(captures / "hs_0.safetensors")
    data["loss_mask"][:10] = 0
    data["token_ids"][2:6] = 41
    pos = torch.arange(40).repeat(3, 1)
    pos[:, 2:6] = torch.tensor([[2, 2, 2, 2], [2, 2, 3, 3], [2, 3, 2, 3]])
    pos[:, 6:] -= 2
    data.update(mrope_positions=pos, image_grid_thw=torch.tensor([[1, 4, 4]]))
    path = captures / "image.safetensors"
    model = tiny()
    save_file(
        data,
        path,
        metadata={
            "capture_ids": json.dumps(model.target_layer_ids),
            "modality": "image",
        },
    )
    batch = read_capture(path, model.target_layer_ids)
    keep = ablate._image_rows(path, batch, tmp_path / "vision")
    assert keep.tolist() == [0, 1, *range(6, 40)]
    a, docs = torch.tensor([10, 13]), batch["document_ids"][0]
    slots = pos[0, a, None] + torch.arange(16)
    context, x = torch.randn(40, 32), torch.randn(2, 16, 32)
    attn = model.top[-1]
    attn.lag_o.weight.normal_(std=0.1)
    expected = attn(x, context[keep], a - 4, docs[keep], pos[:, keep], slots)
    context[2:6] = float("nan")
    actual = attn(x, context, a, docs, pos, slots, context_rows=keep)
    torch.testing.assert_close(actual, expected)
    records = list(
        ablate._evaluate_group(
            model, (path,), tmp_path / "vision", "remove-image-kv", ["off"], 8, "cpu"
        )
    )
    assert {r["removed_rows"] for r in records if r["intervention"] != "baseline"} == {
        4
    }
    batch["input_ids"][0, 2] = 5
    with pytest.raises(ValueError, match="placeholders"):
        ablate._image_rows(path, batch, tmp_path / "vision")


def test_swap_distinct_documents_same_answer_offset(tiny, tmp_path, captures):
    model = tiny()
    data = load_file(captures / "hs_0.safetensors")
    files = (captures / "a.safetensors", captures / "b.safetensors")
    for i, path in enumerate(files):
        data["loss_mask"][: 8 + 4 * i] = 0
        data["token_ids"][0] = 4 + i
        data["aux_hidden_states"] = data["aux_hidden_states"] * (-1 if i else 1)
        save_file(
            data, path, metadata={"capture_ids": json.dumps(model.target_layer_ids)}
        )
    states, histories = [], []

    def observe(_, args):
        states.append(args[1])
        histories.append(args[2])

    with model.top[0].register_forward_pre_hook(observe):
        records = list(
            ablate._evaluate_group(
                model, files, tmp_path, ablate.SWAP, ["on"], 32, "cpu"
            )
        )
    assert len(records) == 2 * 2 * 12
    assert not torch.equal(states[0], states[2])
    assert states[1] is states[2] and states[3] is states[0]
    assert histories[0] is histories[1] and histories[2] is histories[3]
    for r in records:
        if r["intervention"] == ablate.SWAP:
            assert r["sample"] != r["donor"]
            assert r["donor_anchor"] - r["anchor"] == (4 if r["sample"] == "a" else -4)
    with pytest.raises(ValueError, match="distinct"):
        list(
            ablate._evaluate_group(
                model, (files[0], files[0]), tmp_path, ablate.SWAP, ["on"], 32, "cpu"
            )
        )
    pairs = tmp_path / "pairs.json"
    pairs.write_text(json.dumps([[p.name for p in files]]))
    assert ablate._groups(captures, pairs) == [files]
    pairs.write_text(json.dumps([[files[0].name] * 2]))
    with pytest.raises(ValueError, match="repeated"):
        ablate._groups(captures, pairs)


@pytest.mark.parametrize("treatment", ["zero-recurrent", "window-4096"])
def test_paired_cli(tiny, captures, verifier, tmp_path, capsys, treatment):
    tiny().save_draft(tmp_path / "draft")
    output = tmp_path / "rows.jsonl"
    ablate.main(
        [
            "--data",
            str(captures),
            "--checkpoint",
            str(tmp_path / "draft"),
            "--verifier",
            str(verifier[0]),
            "--device",
            "cpu",
            "--intervention",
            treatment,
            "--anchors",
            "7",
            "--pointer",
            "both",
            "--out",
            str(output),
        ]
    )
    report = json.loads(capsys.readouterr().out)
    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(records) == 4 * 24
    for name in ("baseline", treatment):
        on, off = [
            report["pointer"][mode][name]["greedy"]["all"]["al"]
            for mode in ("on", "off")
        ]
        assert report["pointer_on_vs_off_pct"][name] == pytest.approx(
            100 * (on / off - 1)
        )
    for mode in ("on", "off"):
        pair = report["pointer"][mode]
        for name in (treatment, "baseline"):
            assert pair[name]["anchors"]["all"]["anchors"] == 24
            assert [
                r["anchor"]
                for r in records
                if r["pointer"] == mode and r["intervention"] == name
            ] == list(range(24))
        if treatment == "window-4096":
            assert pair["anchors_past_window"] == 0
            assert pair["offline_al_change_pct"] == 0
