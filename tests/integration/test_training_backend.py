# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Exercise training backend selection without allocating a GPU or compiling kernels."""

from __future__ import annotations

import json
import runpy
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from linear_spec.speculators_ext import train

ROOT = Path(__file__).resolve().parents[2]


def draft(width=2048, start=20, **overrides):
    config = SimpleNamespace(
        transformer_layer_config=SimpleNamespace(
            hidden_size=width, num_hidden_layers=0
        ),
        top_layers=list(range(start, start + 4)),
        top_lift_rank=256,
        block_size=16,
        markov_pointer=True,
        markov_head="gdn",
        markov_rank=256,
    )
    vars(config).update(overrides)
    return SimpleNamespace(config=config, enable_paper_training=Mock())


@pytest.mark.parametrize(
    "width,start,version", [(2048, 20, "v3"), (2560, 28, "v2"), (4096, 28, "v3")]
)
@pytest.mark.parametrize("backend,rows", [("auto", None), ("paper", 48)])
def test_paper_layouts(width, start, version, backend, rows):
    from linear_spec.speculators_ext.paper_loss import paper_version

    model = draft(width, start)
    model.enable_paper_training.return_value = paper_version(model.config)
    selected = train._configure_backend(
        model, backend=backend, device="cuda", ce_rows=rows
    )
    assert selected == train.TrainingBackend("paper", rows or 2048, version)
    model.enable_paper_training.assert_called_once_with()


@pytest.mark.parametrize(
    "layout",
    [
        {"width": 64},
        {"start": 28},
        {"block_size": 8},
        {"top_lift_rank": 32},
        {"markov_pointer": False},
        {"markov_rank": 128},
        {"top_layers": [], "markov_head": "none"},
        {"top_layers": [], "markov_head": "vanilla"},
    ],
)
def test_unsupported_layouts_require_reference(layout):
    model = draft(**layout)
    selected = train._configure_backend(
        model, backend="auto", device="cuda", ce_rows=None
    )
    assert selected == train.TrainingBackend("reference", 256)
    with pytest.raises(ValueError, match="compatible LinearSpec"):
        train._configure_backend(model, backend="paper", device="cuda", ce_rows=16)
    model.enable_paper_training.assert_not_called()


@pytest.mark.parametrize(
    "backend,device,rows",
    [("auto", "cpu", None), ("auto", "cuda", 13), ("reference", "cuda", 48)],
)
def test_reference_preserves_chunk_size(backend, device, rows):
    model = draft()
    selected = train._configure_backend(
        model, backend=backend, device=device, ce_rows=rows
    )
    assert selected == train.TrainingBackend("reference", rows or 256)
    model.enable_paper_training.assert_not_called()


@pytest.mark.parametrize("rank", [0, 1])
def test_backend_before_hooks_optimizer_and_ddp(tmp_path, monkeypatch, capsys, rank):
    # Stop at the DDP boundary. No process group or device is needed to check
    # hook ordering and the rank-zero diagnostic for a restored draft.
    events = Mock()
    model = events.model
    model.config = draft().config
    model.to.return_value = model.train.return_value = model
    model.enable_paper_training.return_value = "v3"
    events.wrap.side_effect = RuntimeError("reached DDP")
    monkeypatch.setattr(train, "_new_model", lambda args: model)
    monkeypatch.setattr(train, "optimizer_for", events.optimizer)
    monkeypatch.setattr(train.torch, "manual_seed", lambda seed: None)
    (tmp_path / "example.safetensors").touch()
    args = SimpleNamespace(
        captures=tmp_path,
        output=tmp_path / "out",
        seed=0,
        device="cuda",
        backend="auto",
        ce_rows=None,
        reference_ce_rows=256,
        lr=0.001,
        gradient_checkpointing=True,
        init_draft=tmp_path,
        arm=None,
    )
    workers = SimpleNamespace(
        rank=rank,
        checked=lambda stage: nullcontext(),
        manifest=lambda paths, block: (paths, 0),
        wrap=events.wrap,
    )
    with pytest.raises(RuntimeError, match="reached DDP"):
        train._train(args, workers)
    assert events.mock_calls == [
        call.model.to("cuda"),
        call.model.train(),
        call.model.enable_paper_training(),
        call.model.gradient_checkpointing_enable(),
        call.optimizer(model, 0.001),
        call.wrap(model),
    ]
    output = capsys.readouterr().out
    if rank == 0:
        assert json.loads(output) == {
            "backend": "paper",
            "ce_rows": 2048,
            "paper_version": "v3",
        }
    else:
        assert not output


def test_paper_setup_errors_are_not_swallowed():
    model = draft()
    model.enable_paper_training.side_effect = RuntimeError("kernel setup failed")
    with pytest.raises(RuntimeError, match="kernel setup failed"):
        train._configure_backend(model, backend="auto", device="cuda", ce_rows=None)


@pytest.mark.parametrize(
    "device,rows,reason",
    [("cpu", "16", "--device cuda"), ("cuda", "13", "multiple of 16")],
)
@pytest.mark.parametrize("local", [False, True])
def test_explicit_paper_errors_before_io(
    tmp_path, monkeypatch, capsys, local, device, rows, reason
):
    args = [
        "--backend",
        "paper",
        "--device",
        device,
        "--ce-rows",
        rows,
        "--arm",
        "linearspec-2b",
        "--model",
        "unused",
    ]
    output = tmp_path / "run"
    with pytest.raises(SystemExit) as exc:
        if local:
            script = ROOT / "examples/train_local.py"
            monkeypatch.setattr(
                sys,
                "argv",
                [
                    str(script),
                    *args,
                    "--train",
                    "a",
                    "--eval",
                    "b",
                    "--work-dir",
                    str(output),
                ],
            )
            runpy.run_path(str(script), run_name="__main__")
        else:
            train.main(
                [*args, "--captures", "a", "--output", str(output)],
                default_arms=ROOT / "configs/e3/arms.json",
            )
    assert exc.value.code == 2
    assert reason in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("backend,rows", [("auto", None), ("reference", 13)])
def test_local_worker_reports_resolved_backend(monkeypatch, backend, rows):
    worker = runpy.run_path(str(ROOT / "examples/train_local.py"))["_worker"]
    argv = [
        "--model",
        "target",
        "--captures",
        "captures",
        "--output",
        "new",
        "--arm",
        "linearspec-2b",
        "--device",
        "cpu",
        "--backend",
        backend,
    ]
    if rows is not None:
        argv.extend(["--ce-rows", str(rows)])

    def run(args):
        assert args.backend == backend and args.ce_rows == rows
        return train._configure_backend(
            draft(),
            backend=args.backend,
            device=args.device,
            ce_rows=args.ce_rows,
            reference_ce_rows=args.reference_ce_rows,
        )

    monkeypatch.setattr(train, "train", run)
    monkeypatch.setattr(sys, "argv", [])
    result = Mock()
    worker("linear_spec.speculators_ext.train", argv, "cpu", result)
    result.send.assert_called_once_with(
        {
            "backend": "reference",
            "ce_rows": rows or 64,
            "paper_version": None,
            "peak_cuda_allocated_bytes": None,
        }
    )
