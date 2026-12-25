# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Check packed training against independent documents on a tiny CPU verifier."""

from __future__ import annotations

import json
import math
from argparse import Namespace
from functools import partial
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from linear_spec.data.packing import Document, anchor_mask, collate
from linear_spec.speculators_ext.train import main, read_capture

ARMS = Path(__file__).resolve().parents[2] / "configs/e3/arms.json"
LAYERS = list(range(19, 24))


def _record(length, *, image=False, start=0):
    rows = torch.arange(length)
    data = {
        "token_ids": (rows % 4 + 1).long(),
        "loss_mask": (rows >= start).long(),
        "aux_hidden_states": torch.randn(length, 5, 32).bfloat16(),
        "target_ids": (rows * 13 + 7) % 64,
    }
    if image:
        axes = rows.repeat(3, 1)
        axes[:, 2:6] = torch.tensor([[2, 2, 2, 2], [2, 2, 3, 3], [2, 3, 2, 3]])
        axes[:, 6:] -= 2
        data.update(mrope_positions=axes, mrope_position_delta=torch.tensor([-2]))
    return data


def _save(path, data):
    meta = {"capture_ids": json.dumps(LAYERS)}
    if "mrope_positions" in data:
        meta["modality"] = "image"
    save_file(data, path, metadata=meta)
    return path


def _model(verifier, family="linear"):
    pytest.importorskip("speculators")
    from linear_spec.speculators_ext.config_builder import build_config
    from linear_spec.speculators_ext.packing import PackedDraftModel

    torch.manual_seed(19)
    options = {"markov_head": "vanilla" if family == "dspark" else "none"}
    if family == "dflash-gdn":
        options.update(markov_head="gdn", markov_state_layer=22)
    if family == "linear":
        options.update(
            top_layers=LAYERS[1:],
            top_feature_at=[20],
            top_feature_loss=0.1,
            top_lift_rank=8,
            top_lift_kv=[19, 23],
            top_lift_conv=[20, 21, 22],
            markov_head="gdn",
            markov_pointer=True,
            markov_pointer_layer=23,
            markov_state_layer=22,
        )
    config = build_config(
        str(verifier[0]),
        LAYERS,
        [],
        [],
        0 if family == "linear" else 2,
        mask_token_id=63,
        draft_attn_impl="eager",
        markov_rank=8,
        sliding_window=7,
        **options,
    )
    model = PackedDraftModel(config)
    model.load_verifier_weights()
    # Exercise the lagged values, recurrent head and pointer, not just their
    # zero-initialized output projections.
    if family == "dflash-gdn":
        with torch.no_grad():
            model.markov.out.weight.normal_(std=0.05)
    if family == "linear":
        with torch.no_grad():
            for module in (
                model.top_lift_dec,
                model.top[-1].lag_o,
                model.markov.out,
                model.markov.pointer.value,
                model.markov.pointer.gate_out,
            ):
                module.weight.normal_(std=0.05)
    return model


def _pack(model, paths, budget):
    read = partial(read_capture, config=model.config, packed=True)
    docs = [Document.inspect(p, read(p), budget, 16) for p in paths]
    batch = collate(
        docs, read, budget, 16, mrope=bool(model.top) and any(d.image for d in docs)
    )
    batch["hidden_states"] = batch["hidden_states"].float()
    return docs, batch


def test_start_mask_is_separate_from_sparse_slot_supervision():
    mask = torch.tensor(
        [[1, 0, 1, 0, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0]], dtype=torch.bool
    )
    docs = torch.tensor([[0] * 7 + [1] * 6 + [-1] * 2])
    before = mask.clone()
    starts = anchor_mask(mask, docs, 4)
    assert starts[0].nonzero().flatten().tolist() == [0, 2, 7, 8]
    assert torch.equal(mask, before)
    mask[0, 2] = False  # no supervised proposal after 0
    assert not anchor_mask(mask, docs, 4)[0, 0]
    assert not anchor_mask(mask[:, :4], docs[:, :4], 4).any()


@pytest.mark.parametrize("budget,first", [(8192, 4097), (40960, 40000)])
def test_exact_phase_widths(budget, first):
    def read(path):
        size = int(path.name)
        rows = torch.arange(size)[None]
        return {
            "input_ids": rows % 64,
            "target_ids": (rows + 3) % 64,
            "loss_mask": torch.ones_like(rows, dtype=torch.bool),
            "document_ids": torch.zeros_like(rows),
            "hidden_states": rows.float().unsqueeze(-1),
        }

    paths = [Path(str(first)), Path(str(budget - first))]
    docs = [Document.inspect(p, read(p), budget, 16) for p in paths]
    batch = collate(docs, read, budget, 16, mrope=False)
    assert batch["input_ids"].numel() == budget
    assert batch["position_ids"][0, first - 1 : first + 2].tolist() == [first - 1, 0, 1]
    assert batch["target_ids"][0, first : first + 3].tolist() == [3, 4, 5]
    starts = anchor_mask(batch["loss_mask"], batch["document_ids"], 16)
    assert starts.sum() == budget - 32
    assert not starts[0, first - 16 : first].any() and not starts[0, -16:].any()
    assert starts[0, first] and starts[0, first - 17]


@pytest.mark.parametrize("family", ["linear", "dflash", "dspark", "dflash-gdn"])
@pytest.mark.parametrize("image", [False, True])
def test_packed_matches_standalone_logits_labels_and_gradients(
    verifier, tmp_path, family, image
):
    model = _model(verifier, family).train()
    from linear_spec.speculators_ext.model import LinearSpecDraftModel

    model.check_packing(128)
    standalone = LinearSpecDraftModel(model.config).train()
    standalone.load_verifier_weights()
    standalone.load_state_dict(model.state_dict())
    # A non-chunk-aligned boundary, repeated bigrams, and an anchor at the
    # very first row of the second document stress the state and prefix resets.
    paths = [
        _save(tmp_path / "a.safetensors", _record(85, image=image, start=64)),
        _save(tmp_path / "b.safetensors", _record(24)),
    ]
    docs, packed = _pack(model, paths, 128)
    assert [d.anchors for d in docs] == [5, 8]
    assert packed["document_ids"].tolist() == [[0] * 85 + [1] * 24 + [-1] * 19]
    assert packed["hidden_states"].shape == (1, 128, 160)
    for key, tensor in packed.items():
        if key != "document_ids":
            assert not (
                tensor[:, 109:] if key == "hidden_states" else tensor[..., 109:]
            ).any()
    assert packed["position_ids"].ndim == (3 if image and family == "linear" else 2)
    singles = [read_capture(p, model.config) for p in paths]
    for batch in singles:
        batch["hidden_states"] = batch["hidden_states"].float()
    if image and family == "linear":
        pos = packed["position_ids"]
        assert torch.equal(pos[..., :85], singles[0]["position_ids"])
        assert torch.equal(pos[..., 85:109], torch.arange(24).expand(1, 3, 24))
    else:
        assert torch.equal(packed["position_ids"][0, 85:109], torch.arange(24))
    with torch.no_grad():
        _, logits, labels, mask, rows = model._backbone_forward(
            **packed, max_anchors=13, verifier_last_hidden_states=None
        )
        assert rows.view(-1, 16)[:, 0].tolist() == [*range(64, 69), *range(85, 93)]
        assert mask.sum() == 13 * 15 and not mask[:, ::16].any()
        assert torch.equal(labels[mask], packed["target_ids"][:, rows - 1][mask])
        for batch, doc, start in zip(singles, docs, [0, 5], strict=True):
            _, expected, _, _, _ = standalone._backbone_forward(
                **batch, max_anchors=doc.anchors, verifier_last_hidden_states=None
            )
            torch.testing.assert_close(
                logits[:, start * 16 : (start + doc.anchors) * 16],
                expected,
                rtol=1e-4,
                atol=2e-6,
            )
    # Three invalid anchor rows are shape padding, not extra supervision.
    model.gradient_checkpointing_enable()
    _, loss, metrics = model(**packed, max_anchors=16, ce_rows=32)
    assert metrics["full_acc_total"] == 13 * 15
    loss.backward()
    gradients = {n: p.grad for n, p in model.named_parameters() if p.requires_grad}
    standalone.gradient_checkpointing_enable()
    expected = 0.0
    for doc, batch in zip(docs, singles, strict=True):
        _, local, _ = standalone(**batch, max_anchors=doc.anchors, ce_rows=32)
        weighted = local * (doc.anchors / 13)
        expected += weighted.item()
        weighted.backward()
    assert loss.item() == pytest.approx(expected, rel=2e-5)
    for name, param in standalone.named_parameters():
        if param.requires_grad:
            assert gradients[name] is not None
            torch.testing.assert_close(
                gradients[name], param.grad, rtol=2e-4, atol=2e-6, msg=name
            )


LENGTHS = [33, 42, 27, 48, 41, 39, 48, 38]


def _corpus(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    for i, length in enumerate(LENGTHS):
        _save(folder / f"{i}.safetensors", _record(length, start=8, image=i == 2))
    _save(folder / "short.safetensors", _record(24, start=8))
    _save(folder / "empty.safetensors", _record(0))
    return folder


def _logs(capsys):
    return [
        json.loads(line)
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("{")
    ]


def test_packed_warmup_matches_optimizer_first_cosine():
    from linear_spec.speculators_ext.train import _schedule

    assert [_schedule(i, 75, packed=True) for i in range(4)] == pytest.approx(
        [0, 1 / 3, 2 / 3, 1]
    )
    assert _schedule(39, 75, packed=True) == pytest.approx(0.5)
    assert _schedule(0, 75) == pytest.approx(1 / 3)


def test_cli_schedule_restore_and_cap(verifier, tmp_path, capsys):
    pytest.importorskip("speculators")
    from linear_spec.speculators_ext.model import LinearSpecDraftModel

    folder = _corpus(tmp_path)
    # Real 2B arm and lift rank, synthetic dimensions and weights.
    lift = tmp_path / "fit.pt"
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
            "E": torch.randn(192, 256) * 0.05,
            "D": torch.randn(256, 512) * 0.05,
            "c": torch.zeros(512),
            "mx": torch.zeros(192),
            "sx": torch.ones(192),
        },
        lift,
    )
    common = [
        "--model",
        str(verifier[0]),
        "--captures",
        str(folder),
        "--max-anchors",
        "4",
        "--epochs",
        "2",
        "--log-every",
        "1",
        "--seed",
        "0",
    ]
    short = tmp_path / "short"
    main(
        [
            *common,
            "--arm",
            "linearspec-2b",
            "--lift-init",
            str(lift),
            "--mask-token-id",
            "63",
            "--pack-length",
            "80",
            "--output",
            str(short),
        ],
        default_arms=ARMS,
    )
    logs = _logs(capsys)
    summary = logs.pop()
    assert [row["epoch"] for row in logs] == [1] * 5 + [2] * 6
    assert [row["lr"] for row in logs] == pytest.approx(
        [8.5e-4 * (1 + math.cos(math.pi * i / 11)) / 2 for i in range(11)]
    )
    assert max(row["anchors"] for row in logs) == 4
    assert summary == {
        "steps": 11,
        "skipped_documents": 2,
        "output": str(short),
        "pack_length": 80,
        "world_size": 1,
        "packs_trained": 11,
        "documents_trained": 16,
        "tokens_trained": sum(LENGTHS) * 2,
        "padding_tokens": 11 * 80 - sum(LENGTHS) * 2,
        "dropped_documents_by_epoch": [0, 0],
    }
    # The ordinary loader needs no training adapter or copy of the fit.
    lift.unlink()
    restored = LinearSpecDraftModel.from_pretrained(short, verifier=str(verifier[0]))
    assert type(restored) is LinearSpecDraftModel
    long = tmp_path / "long"
    main(
        [
            *common,
            "--init-draft",
            str(short),
            "--total-seq-len",
            "120",
            "--lr",
            "2.8e-4",
            "--max-steps",
            "2",
            "--output",
            str(long),
        ]
    )
    logs = _logs(capsys)
    assert logs[-1]["dropped_documents_by_epoch"] == [None]
    assert logs[-1]["documents_trained"] > 2
    assert logs[-1]["tokens_trained"] + logs[-1]["padding_tokens"] == 240
    assert [row["lr"] for row in logs[:-1]] == pytest.approx([2.8e-4, 1.4e-4])
    updated = load_file(long / "model.safetensors")
    assert not torch.equal(restored.top_lift_dec.weight, updated["top_lift_dec.weight"])


def test_ddp_plans_use_shared_manifest_and_match_sampler(
    verifier, tmp_path, monkeypatch
):
    model = _model(verifier)
    from speculators.train.distributed_batch_sampler import (
        MultipackDistributedBatchSamplerV2,
    )
    from linear_spec.speculators_ext.distributed import Workers, dist
    from linear_spec.speculators_ext.packing import PackedPlan

    # Exercise both rank plans against the installed sampler without sockets.
    shared = []

    def broadcast(values, src):
        assert src == 0
        if not shared:
            shared.extend(values)
        values[:] = shared

    monkeypatch.setattr(dist, "broadcast_object_list", broadcast)
    monkeypatch.setattr(dist, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda output, obj: output.__setitem__(slice(None), [obj, obj]),
    )
    args = Namespace(
        pack_length=80,
        epochs=2,
        seed=0,
        max_steps=None,
        max_anchors=8,
        log_every=1,
        lr=0.001,
    )
    paths = sorted(_corpus(tmp_path).iterdir())
    reader = partial(read_capture, config=model.config, packed=True)
    plans = [
        PackedPlan(
            args, Workers("cpu", rank, 2), model, paths if rank == 0 else [], reader
        )
        for rank in range(2)
    ]
    assert all(p.horizon == 5 and p.sizes == [3, 2] and p.skipped == 2 for p in plans)
    for epoch in range(2):
        seen = []
        for rank, plan in enumerate(plans):
            reference = MultipackDistributedBatchSamplerV2(80, LENGTHS, 2, rank, seed=0)
            reference.set_epoch(epoch)
            for indices, expected in zip(plan.batches(epoch), reference, strict=True):
                assert list(indices) == list(expected)
                seen.extend(indices)
                batch, count = plan.load(indices)
                assert batch["position_ids"].shape == (1, 3, 80)
                assert count == sum(LENGTHS[i] - 24 for i in indices)
                assert (batch["document_ids"] >= 0).sum() == sum(
                    LENGTHS[i] for i in indices
                )
        assert len(set(seen)) == len(seen) == 8 - epoch
        totals = torch.tensor([len(seen), sum(LENGTHS[i] for i in seen)])
        with monkeypatch.context() as mp:
            mp.setattr(
                dist, "all_reduce", lambda counts, total=totals: counts.copy_(total)
            )
            for plan in plans:
                plan.finish_epoch(epoch)
    assert plans[0].summary(5) == plans[1].summary(5)
    assert plans[0].summary(5)["documents_trained"] == 15
    assert plans[0].summary(5)["dropped_documents_by_epoch"] == [0, 1]
    monkeypatch.setattr(
        dist, "all_gather_object", lambda output, obj: output.__setitem__(0, obj)
    )
    with pytest.raises(ValueError, match="differ across ranks"):
        Workers("cpu", 0, 2).check_schedule((1,))


def test_reject_unsupported_or_changed_captures(verifier, tmp_path):
    model = _model(verifier)
    from linear_spec.speculators_ext.packing import _manifest

    read = partial(read_capture, config=model.config, packed=True)
    path = tmp_path / "a.safetensors"
    _save(path, _record(41))
    with pytest.raises(ValueError, match="exceed --pack-length"):
        _manifest([path], read, 40, 16, 1)
    with pytest.raises(ValueError, match="at least 2 eligible"):
        _manifest([path], read, 80, 16, 2)
    docs, _ = _manifest([path], read, 80, 16, 1)
    _save(path, _record(40))
    with pytest.raises(ValueError, match="changed"):
        collate(docs, read, 80, 16, mrope=False)
    bad = _record(41)
    bad["aux_hidden_states"][3, 1, 0] = float("nan")
    _save(path, bad)
    with pytest.raises(ValueError, match="non-finite"):
        collate(docs, read, 80, 16, mrope=False)
    bad = _record(16)
    bad["target_ids"][0] = -1
    _save(path, bad)
    with pytest.raises(ValueError, match="vocabulary"):
        _manifest([path], read, 80, 16, 1)
    _save(path, {**_record(40), "document_ids": torch.arange(40)})
    with pytest.raises(ValueError, match="single text or image"):
        read(path)
    _save(path, _record(257))
    with pytest.raises(ValueError, match="context limit"):
        read(path)
    with pytest.raises(ValueError, match="must exceed"):
        model.check_packing(16)
    model.top[-1].rotary.rope_type = "dynamic"
    with pytest.raises(ValueError, match="fixed default rotary"):
        model.check_packing(80)


@pytest.mark.parametrize("budget", ["0", "-1", "40961"])
def test_reject_invalid_cli_budget(budget):
    with pytest.raises(SystemExit) as error:
        main(
            [
                "--model",
                "unused",
                "--init-draft",
                "unused",
                "--captures",
                "unused",
                "--output",
                "unused",
                "--pack-length",
                budget,
            ]
        )
    assert error.value.code == 2
