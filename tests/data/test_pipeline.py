# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Small, synthetic tests of the local text pipeline. No model files or network."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from linear_spec.data import prompts, regen_filter, regenerate


def put(path: Path, *rows: dict) -> str:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_select_across_inputs_and_exclude(tmp_path):
    a = put(
        tmp_path / "a",
        {"prompt": "skip"},
        {"messages": [{"role": "assistant", "content": "not a prompt"}]},
        {
            "conversations": [
                {"from": "system", "value": "ignore"},
                {"from": "human", "value": "  first\n  line  "},
                {"from": "assistant", "value": "ignore"},
            ]
        },
    )
    b = put(
        tmp_path / "b",
        {"prompt": "first line"},
        {"messages": [{"role": "user", "content": "second"}]},
        {"prompt": "past the limit"},
    )
    exclude = put(tmp_path / "seen", {"id": prompts.prompt_id("skip")})
    out = tmp_path / "selected"
    prompts.main(
        ["--input", a, b, "--exclude", exclude, "--limit", "2", "--output", str(out)]
    )
    rows = read(out)
    assert [r["id"] for r in rows] == [
        prompts.prompt_id(s) for s in ("first line", "second")
    ]
    assert rows[0]["conversations"] == [{"role": "user", "content": "first\n  line"}]
    with pytest.raises(FileExistsError):
        prompts.main(["--input", a, "--output", a])
    assert read(Path(a))[0] == {"prompt": "skip"}


def test_length_filter_is_inclusive():
    rows = [{"prompt": s} for s in ("1", "22", "333", "4444")]
    result = prompts.select(rows, count_tokens=len, min_tokens=2, max_tokens=3)
    assert [r["prompt_tokens"] for r in result] == [2, 3]


def test_local_engine_to_phase_files(tmp_path, monkeypatch):
    class Engine:
        def __init__(self, **kwargs):
            assert kwargs["model"] == str(tmp_path.resolve())
            assert kwargs["enable_prefix_caching"] is False
            assert kwargs["trust_remote_code"] is False

        def chat(self, messages, *, sampling_params, chat_template_kwargs, use_tqdm):
            thinking = chat_template_kwargs["enable_thinking"]
            assert sampling_params["temperature"] == (1.0 if thinking else 0.7)
            result = []
            for conversation in messages:
                n = int(conversation[0]["content"])
                item = SimpleNamespace(
                    token_ids=(7,) * n, finish_reason="length" if n == 3 else "stop"
                )
                result.append(SimpleNamespace(prompt_token_ids=[1, 2], outputs=[item]))
            return result

    monkeypatch.setitem(
        sys.modules, "vllm", SimpleNamespace(LLM=Engine, SamplingParams=dict)
    )
    for key in ("HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "VLLM_NO_USAGE_STATS"):
        monkeypatch.setenv(key, "1")
    put(tmp_path / "config.json", {})
    selected = list(prompts.select({"prompt": str(i)} for i in range(6)))
    source = put(tmp_path / "prompts", *selected)
    raw, short, long = (tmp_path / s for s in ("raw", "short", "long"))
    regenerate.main(
        [
            "--input",
            source,
            "--model",
            str(tmp_path),
            "--output",
            str(raw),
            "--thinking-fraction",
            "0.5",
            "--batch-size",
            "4",
        ]
    )
    rows = read(raw)
    assert [r["id"] for r in rows] == [r["id"] for r in selected]
    assert {r["metadata"]["enable_thinking"] for r in rows} == {False, True}
    assert rows[2]["input_ids"] == [1, 2, 7, 7]
    assert rows[2]["loss_mask"] == [0, 0, 1, 1]
    regen_filter.main(
        [
            "--input",
            str(raw),
            "--output",
            str(short),
            "--long-output",
            str(long),
            "--split-at",
            "4",
            "--max-total-tokens",
            "6",
            "--replay-fraction",
            "1",
        ]
    )
    assert read(short) == rows[1:3]
    assert read(long) == [rows[1], rows[2], rows[4]]


def test_block_size_filter_counts_generated_tokens_only(tmp_path):
    rows = [
        {"input_ids": [1] * (n + 8), "loss_mask": [0] * 8 + [1] * n} for n in (16, 17)
    ]
    source = put(tmp_path / "raw", *rows)
    output = tmp_path / "kept"
    regen_filter.main(
        ["--input", source, "--output", str(output), "--min-generated-tokens", "17"]
    )
    assert read(output) == [rows[1]]


def test_replay_is_stable_by_primary_id():
    def phase(key, suffix):
        row = {"primary_id": key, "id": key + suffix, "input_ids": [1, 2]}
        return regen_filter.route(row, 2, 0.5)

    keys = [str(i) for i in range(100)]
    decisions = {key: phase(key, "a") for key in keys}
    assert set(decisions.values()) == {(True, True), (True, False)}
    assert decisions == {key: phase(key, "b") for key in reversed(keys)}


@pytest.mark.parametrize(
    ("tokens", "mask"),
    [
        ([1], [0, 1]),
        ([True, 1], [0, 1]),
        ([-2, 1], [0, 1]),
        ([1, 2], [0, 2]),
        ([1, 2], [1, 1]),
        ([1, 2, 3], [0, 1, 0]),
        ([1, 2], [0, 1.0]),
    ],
)
def test_malformed_row_does_not_publish_partial_file(tmp_path, tokens, mask):
    source = put(
        tmp_path / "raw",
        {"input_ids": [1, 2], "loss_mask": [0, 1]},
        {"input_ids": tokens, "loss_mask": mask},
    )
    output = tmp_path / "kept"
    with pytest.raises(ValueError, match="raw:2"):
        regen_filter.main(["--input", source, "--output", str(output)])
    assert not output.exists()


def test_nonlocal_model_is_rejected_before_import(tmp_path):
    with pytest.raises(SystemExit):
        regenerate.main(
            [
                "--input",
                str(tmp_path / "empty"),
                "--model",
                "not-a-local-model-dir",
                "--output",
                str(tmp_path / "new"),
            ]
        )
    assert not (tmp_path / "new").exists()
