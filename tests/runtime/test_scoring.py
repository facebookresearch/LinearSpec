# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Offline workload -> saved benchmark rows -> task quality, without a server."""

import base64
import json
import sys
from io import BytesIO

import pytest

from linear_spec.eval import benchmark, score, workloads
from linear_spec.eval.score_metrics import answer_key, score_answer


def write(path, *rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class Characters:
    """A reversible tokenizer for CLI tests in the core environment."""

    def apply_chat_template(
        self, messages, *, tokenize, add_generation_prompt, enable_thinking
    ):
        assert not tokenize and add_generation_prompt
        return messages[0]["content"] + ("<think>" if enable_thinking else "<direct>")

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, *, skip_special_tokens=False):
        assert not skip_special_tokens
        return "".join(map(chr, ids))


@pytest.fixture
def prepare(tmp_path, monkeypatch):
    monkeypatch.setattr(workloads, "_tokenizer", lambda path: Characters())

    def build(family, task, *rows, references=True):
        args = [
            family,
            "--output",
            str(tmp_path / "prompts"),
            "--manifest",
            str(tmp_path / "inventory"),
        ]
        if family != "pages":
            args += ["--tokenizer", str(tmp_path)]
        if family == "retrieval":
            args += ["--lengths", "512", "1K"]
        else:
            args += ["--task", task, "--input", str(write(tmp_path / "source", *rows))]
        if references:
            args += ["--references", str(tmp_path / "refs")]
        workloads.main(args)
        return read(tmp_path / "prompts")

    return build


def completion(prompt, text, finish="stop"):
    ids = Characters().encode(text) or [0]
    return {
        "id": prompt["id"],
        "request_sha256": benchmark.request_fingerprint(
            benchmark.request_body(prompt, 4096)
        ),
        "prompt_tokens": len(prompt["input_ids"]),
        "text": text,
        "completion_tokens": len(ids),
        "output_ids": ids,
        "finish": finish,
    }


def grade(task, text, **source):
    return score_answer({"task": task, **answer_key(task, source)}, text)


def test_private_references_leave_legacy_files_unchanged(prepare, tmp_path):
    source = {
        "id": 4,
        "question": "How many?",
        "answer": "private steps\n#### 1,234",
        "extra": "ignore",
    }
    (prompt,) = prepare("short", "gsm8k", source)
    assert set(prompt) == {"id", "max_new", "input_ids"}
    assert Characters().decode(prompt["input_ids"]) == "How many?<think>"
    inventory = tmp_path / "inventory"
    before = inventory.read_bytes()
    assert b'"answer"' not in before and b"references" not in before
    assert read(tmp_path / "refs") == [
        {
            "id": "short-gsm8k-4",
            "task": "short-gsm8k",
            "answer": "1234",
            "request_sha256": json.loads(before)["requests"][0]["request_sha256"],
        }
    ]
    inventory.unlink()
    (tmp_path / "prompts").unlink()
    assert prepare("short", "gsm8k", source, references=False) == [prompt]
    assert inventory.read_bytes() == before


def test_benchmark_cli_and_tokenizer_preserve_thinking_boundary(
    prepare, tmp_path, monkeypatch, capsys
):
    (row,) = prepare("short", "gsm8k-boxed", {"question": "How many?", "answer": "-12"})
    assert r"\boxed{}" in Characters().decode(row["input_ids"])
    assert row["max_new"] == 4096
    raw = r"\boxed{1}</think> final \boxed{\text{-12}}<|im_end|>"

    def generate(job, *, port, keep):
        assert keep and job[0] == row["id"]
        return {
            "id": job[0],
            "output_ids": Characters().encode(raw),
            "text": "stripped",
            "completion_tokens": len(raw),
            "prompt_tokens": len(row["input_ids"]),
            "finish": "length",
            "verify_ct": 0,
            "decode_s": 0.2,
            "ttft_s": 0.1,
        }

    monkeypatch.setattr(benchmark, "generate", generate)
    saved, refs = tmp_path / "saved", tmp_path / "refs"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "--prompts",
            str(tmp_path / "prompts"),
            "--save-generations",
            "--out",
            str(saved),
        ],
    )
    benchmark.main()
    assert (
        score.score(refs, saved)["tasks"]["short-gsm8k-boxed"]["candidate"]["unparsed"]
        == 1
    )
    monkeypatch.setattr(score, "_tokenizer", lambda path: Characters())
    out = tmp_path / "report.json"
    args = [
        "--references",
        str(refs),
        "--candidate",
        str(saved),
        "--tokenizer",
        str(tmp_path),
        "--out",
        str(out),
    ]
    capsys.readouterr()
    score.main(args)
    report = out.read_text()
    assert json.loads(capsys.readouterr().out) == json.loads(report)
    assert row["id"] not in report and "boxed{" not in report
    assert json.loads(report)["tasks"]["short-gsm8k-boxed"]["candidate"] == {
        "score_pct": 100,
        "missing": 0,
        "unparsed": 0,
        "parsed": 1,
        "length_capped": 1,
    }
    with pytest.raises(SystemExit):
        score.main(args)
    assert out.read_text() == report


@pytest.mark.parametrize(
    "text,expected",
    [
        (r"</think>\boxed{-1,234.50}", 1),
        (r"</think>\boxed{9} then \boxed{\mathrm{-1,234.5}\,kg}", 1),
        (r"</think>\boxed{-1234.5} then \boxed{9}", 0),
        (r"\boxed{-1234.5}", None),
        (r"</think>#### -1234.5", None),
        (r"</think>\boxed{-1234.5} then \boxed{3", None),
        (r"</think>\boxed{-1234.5}</think>", None),
    ],
)
def test_strict_last_box(text, expected):
    assert grade("short-gsm8k", text, answer="solution\n#### -1,234.5") == expected


@pytest.mark.parametrize("task,cap", [("mcq", 1024), ("mcq-thinking", 3072)])
def test_mcq_format_and_policy(prepare, tmp_path, task, cap):
    source = {
        "context": "An excerpt.",
        "question": "What color?",
        "answer": "C",
        "choice_A": "red",
        "choice_B": "green",
        "choice_C": "blue",
        "choice_D": "pink",
    }
    (row,) = prepare("long", task, source)
    text = Characters().decode(row["input_ids"])
    assert "A. red\nB. green\nC. blue\nD. pink" in text and "quoting" in text
    assert row["max_new"] == cap
    thinking = task.endswith("thinking")
    assert text.endswith("<think>" if thinking else "<direct>")
    (ref,) = read(tmp_path / "refs")
    prefix = "</think>" if thinking else ""
    assert score_answer(ref, prefix + "Answer: A\n**Final answer is (C).**") == 1
    assert score_answer(ref, prefix + "Reasoning\n(C).<|im_end|>") == 1
    assert score_answer(ref, prefix + "Answer: D") == 0
    assert score_answer(ref, prefix + "Answer: Cyan") is None
    assert score_answer(ref, prefix + "C is likely") is None
    if thinking:
        assert score_answer(ref, "Answer: C") is None


def test_retrieval_keys_and_partial_credit(prepare, tmp_path):
    rows = prepare("retrieval", None)
    refs = read(tmp_path / "refs")
    assert rows == list(workloads.retrieval_rows(Characters(), [512, 1024], 1, 0))
    for ref, row in zip(refs, rows, strict=True):
        tag = ref["answer"]
        assert Characters().decode(row["input_ids"]).count(tag) == 1
        assert score_answer(ref, tag + "\n") == 1
        assert score_answer(ref, "Answer: " + tag) is None
        assert tag not in (tmp_path / "inventory").read_text()


def test_multi_key_and_tracking(prepare, tmp_path):
    (row,) = prepare("long", "uuid", {"context": "Local filler. " * 300})
    (ref,) = read(tmp_path / "refs")
    prompt = Characters().decode(row["input_ids"])
    assert prompt.count("The UUID for ") == 40
    assert len(ref["answers"]) == 20
    lines = []
    for name, value in ref["answers"].items():
        assert f"{name} is {value}." in prompt
        lines.append(f"- **{name.lower()}**: {value.upper()}")
    assert score_answer(ref, "\n".join(lines)) == 1
    assert score_answer(ref, "\n".join(lines[:3] * 2)) == 3 / 20
    keys = {"12345": ["ABCDE", "FGHIJ"], "22334": ["KLMNO"]}
    assert (
        grade("long-tracking", "12345: ABCDE, XXXXX\n12345: FGHIJ", answers=keys)
        == 0.25
    )
    assert grade("long-tracking", "12345: abcde", answers=keys) is None


def test_text_only_policies():
    assert (
        grade(
            "long-qa",
            "Quoted: something else\n**Answer:** New   York!",
            answers=["NY", "New York"],
        )
        == 1
    )
    assert (
        grade("long-qa", "Paris appears in a quote.\nAnswer: Lyon", answer="Paris") == 0
    )
    assert grade("long-qa-thinking", "<think>Paris", answer="Paris") is None
    assert (
        grade(
            "long-code",
            "```python\n  raise Exception()\n```",
            answer="raise Exception()\npass",
        )
        == 1
    )
    assert grade("long-code", "prose\npass", answer="pass") == 0


def test_page_preparation_and_anls(prepare, tmp_path):
    image = pytest.importorskip("PIL.Image")
    image.new("RGB", (1536, 1536)).save(tmp_path / "page.png")
    (row,) = prepare(
        "pages",
        "docvqa",
        {
            "images": ["page.png"],
            "question": "Which brand?",
            "answers": ["Acme", "Acme Co"],
        },
    )
    assert "Page 1:" in row["text"] and "Acme" not in row["text"]
    with image.open(
        BytesIO(base64.b64decode(row["image_data"][0].split(",")[1]))
    ) as resized:
        assert resized.size == (1024, 1024)
    (ref,) = read(tmp_path / "refs")
    assert ref["request_sha256"] == benchmark.request_fingerprint(
        benchmark.request_body(row, 4096)
    )
    assert score_answer(ref, "Page 1 says “**ACME**.” in bold") == 1
    assert score_answer(ref, "Page 1: axme.") == 0.75
    assert score_answer(ref, "axxe") == 0  # Normalized distance exactly 0.5.
    assert score_answer(ref, "<think>Acme</think>") is None


def test_relaxed_document_match_and_summary():
    assert grade("pages-qa", "The reference mentions catfish", answer="cat") == 0
    assert grade("pages-qa", "It says 'CAT'.", answer="cat") == 1
    assert grade("pages-qa", "1,010", answer="1000", answer_format="Float") == 1
    assert grade("pages-qa", "1,010", answer="1000", answer_format="Integer") == 0
    assert (
        grade("pages-qa", "Revenue: 99", answer=["100", "blue"], answer_format="List")
        == 0.5
    )
    assert (
        grade(
            "pages-qa", "Not answerable.", answer="not answerable", answer_format="None"
        )
        == 1
    )
    assert grade("pages-summary", "A c d", answer="A, b c") == pytest.approx(2 / 3)
    assert grade("pages-summary", "", answer="a report") is None


def test_missing_and_paired_by_id(prepare, tmp_path):
    rows = prepare(
        "long",
        "qa",
        *(
            {"context": f"Doc {i}", "question": "City?", "answer": "Paris"}
            for i in range(3)
        ),
    )
    refs = tmp_path / "refs"
    a, b, c = [
        completion(row, text)
        for row, text in zip(rows, ["Paris", "Paris", ""], strict=True)
    ]
    candidate = write(tmp_path / "cand", c, a)
    baseline = write(tmp_path / "base", a, completion(rows[1], "Lyon"), c)
    result = score.score(refs, candidate)["tasks"]["long-qa"]["candidate"]
    assert result["missing"] == result["unparsed"] == result["parsed"] == 1
    assert result["score_pct"] == pytest.approx(100 / 3)
    with pytest.raises(ValueError, match="all reference ids"):
        score.score(refs, candidate, baseline)
    write(candidate, c, b, a)
    report = score.score(refs, candidate, baseline)
    paired = report["tasks"]["long-qa"]["paired"]
    assert paired["delta_pp"] == pytest.approx(100 / 3)
    assert (paired["wins"], paired["ties"], paired["losses"]) == (1, 2, 0)
    assert paired["ci95_pp"] == [0, 100]
    write(candidate, b, a, c)
    assert score.score(refs, candidate, baseline) == report
    write(candidate, a, {**b, "prompt_tokens": 42}, c)
    with pytest.raises(ValueError, match="prompt token counts"):
        score.score(refs, candidate, baseline)


def test_reject_unbound_or_malformed_results(prepare, tmp_path):
    (row,) = prepare(
        "long", "qa", {"context": "Doc", "question": "City?", "answer": "Paris"}
    )
    refs, saved = tmp_path / "refs", tmp_path / "saved"
    good = completion(row, "Paris")
    capped = benchmark.request_fingerprint(benchmark.request_body(row, 12))
    for changes in (
        {"id": "other"},
        {"request_sha256": capped},
        {"request_sha256": "invalid"},
        {"finish": "other"},
        {"completion_tokens": 1},
        {"text": None},
    ):
        with pytest.raises(ValueError):
            score.score(refs, write(saved, {**good, **changes}))
    for field in ("output_ids", "request_sha256"):
        with pytest.raises(ValueError):
            score.score(
                refs, write(saved, {k: v for k, v in good.items() if k != field})
            )
    with pytest.raises(ValueError, match="unique"):
        score.score(refs, write(saved, good, good))
    (ref,) = read(refs)
    write(saved, good)
    for invalid in (
        [ref, ref],
        [ref, {**ref, "id": "copy"}],
        [{**ref, "task": "unsupported"}],
        [{**ref, "answers": []}],
        [{**ref, "request_sha256": ""}],
    ):
        with pytest.raises(ValueError):
            score.score(write(refs, *invalid), saved)


def test_references_fail_closed(prepare, tmp_path, capsys):
    for family, task, rows in [
        (
            "short",
            "gsm8k",
            [{"question": "Q?", "answer": "#### 1"}, {"question": "Next?"}],
        ),
        ("short", "gsm8k", [{"question": "Q?", "answer": "#### NaN"}]),
        ("short", "humaneval", [{"prompt": "def f():", "answer": "return 1"}]),
        ("long", "qa", [{"context": "ctx", "question": "Q", "answer": "yes"}] * 2),
    ]:
        with pytest.raises(SystemExit):
            prepare(family, task, *rows)
        assert not any(
            (tmp_path / name).exists() for name in ("prompts", "refs", "inventory")
        )
    (tmp_path / "refs").write_text("keep")
    with pytest.raises(SystemExit):
        prepare("retrieval", None)
    assert (tmp_path / "refs").read_text() == "keep"
    with pytest.raises(SystemExit):
        workloads.main(
            [
                "retrieval",
                "--tokenizer",
                str(tmp_path),
                "--output",
                str(tmp_path / "new"),
                "--references",
                str(tmp_path / "new" / "ref"),
            ]
        )
    assert "separate files" in capsys.readouterr().err
    assert not (tmp_path / "new").exists()
