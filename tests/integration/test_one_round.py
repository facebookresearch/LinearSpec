# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Keep the two README traces in sync with the pointer and acceptance helpers."""

import runpy
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "options,decision,result",
    [
        ([], "Accepted: 2 | Target adds: E", "Output: C D E | AL: 3"),
        (["--accept-all"], "Accepted: 3 | Target adds: G", "Output: C D F G | AL: 4"),
    ],
)
def test_one_round(monkeypatch, capsys, options, decision, result):
    example = Path(__file__).resolve().parents[2] / "examples/one_round.py"
    monkeypatch.setattr(sys, "argv", [str(example), *options])
    runpy.run_path(str(example), run_name="__main__")
    assert capsys.readouterr().out.splitlines() == [
        "Prefix: A B C D F X A | B (anchor)",
        "A B -> C",
        "B C -> D",
        "C D -> F",
        "Draft: C D F",
        decision,
        result,
    ]
