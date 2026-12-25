# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Exercise local benchmark preparation with invented records and solid colors."""

from __future__ import annotations

import base64
import gzip
import json
import re
from io import BytesIO
from itertools import count
from pathlib import Path

import pytest

from linear_spec.eval import bench_sources, prepare_bench, score, workloads
from linear_spec.eval.benchmark import request_body, request_fingerprint


class Characters:
    """Make template overhead and accidental answer leakage directly observable."""

    def apply_chat_template(
        self, messages, *, tokenize, add_generation_prompt, enable_thinking, tools=None
    ):
        assert not tokenize
        text = json.dumps(tools) if tools else ""
        for m in messages:
            text += m["role"] + ":" + m["content"] + "\n"
            if "tool_calls" in m:
                text += json.dumps(m["tool_calls"])
        return text + (
            ("think" if enable_thinking else "direct") if add_generation_prompt else ""
        )

    def encode(self, text, *, add_special_tokens, truncation):
        assert not add_special_tokens and not truncation
        return list(map(ord, text))

    def decode(self, tokens, **kwargs):
        return "".join(map(chr, tokens))


def _text(row):
    return Characters().decode(row["input_ids"])


def _json(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


def _jsonl(path, *records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def _read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _image(path, value, size=(64, 64)):
    image = pytest.importorskip("PIL.Image")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.new("RGB", size, (value, 0, 0)).save(path, format="PNG")
    return path.name


def _pixels(row):
    from PIL import Image

    result = []
    for url in row["image_data"]:
        with Image.open(BytesIO(base64.b64decode(url.split(",")[1]))) as img:
            result.append(img.getpixel((0, 0))[0])
    return result


@pytest.fixture
def build(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(workloads, "_tokenizer", lambda path: Characters())
    runs = count()

    def run(dataset, obj, *options, refs=False, error=None):
        case = tmp_path / str(next(runs))
        source = obj if isinstance(obj, Path) else _json(tmp_path / "source.json", obj)
        output, manifest, gold = case / "prompts", case / "inventory", case / "refs"
        args = [
            "--dataset",
            dataset,
            "--input",
            source,
            "--output",
            output,
            "--manifest",
            manifest,
            *options,
        ]
        if dataset in prepare_bench._SHORT or dataset in prepare_bench._LONG:
            args += ["--tokenizer", tmp_path]
        if refs:
            args += ["--references", gold]
        cli = list(map(str, args))
        if error:
            with pytest.raises(SystemExit) as exc:
                prepare_bench.main(cli)
            assert exc.value.code == 2
            assert error in capsys.readouterr().err
            assert not any(p.exists() for p in (output, manifest, gold))
            return
        prepare_bench.main(cli)
        rows = _read(output)
        inventory = json.loads(manifest.read_text())
        assert str(tmp_path) not in manifest.read_text()
        assert inventory["settings"]["dataset"] == dataset
        answers = _read(gold) if refs else []
        assert bool(answers) == refs
        for i, (row, entry) in enumerate(zip(rows, inventory["requests"], strict=True)):
            assert set(row) in (
                {"id", "text", "image_data", "max_new"},
                {"id", "input_ids", "max_new"},
            )
            digest = request_fingerprint(request_body(row, 4096))
            assert entry["id"] == row["id"] and entry["request_sha256"] == digest
            assert entry["images"] == len(row.get("image_data", []))
            if refs:
                assert (
                    answers[i]["id"] == row["id"]
                    and answers[i]["request_sha256"] == digest
                )
        return rows, answers

    return run


def test_split_streaming_gsm_and_score(tmp_path, build):
    directory = tmp_path / "tables" / "data"
    directory.mkdir(parents=True)
    for i in (1, 0):
        _jsonl(
            directory / f"test-{i:05}-of-00002.jsonl",
            {"id": i, "question": f"Q{i}", "answer": "hidden#### 4,242"},
        )
    _jsonl(directory / "train.jsonl", {"question": "not for testing"})
    prompts, keys = build("gsm8k", directory.parent, "--split", "test", refs=True)
    assert [p["id"] for p in prompts] == ["gsm8k-0", "gsm8k-1"]
    assert keys[0]["answer"] == "4242" and keys[0]["task"] == "short-gsm8k-boxed"
    assert all(
        "hidden" not in _text(p) and "4242" not in _text(p) and "\\boxed" in _text(p)
        for p in prompts
    )
    saved = _jsonl(
        tmp_path / "results",
        *[
            {
                "id": k["id"],
                "request_sha256": k["request_sha256"],
                "text": "</think>\\boxed{4242}",
                "prompt_tokens": 1,
                "finish": "stop",
                "output_ids": [1],
                "completion_tokens": 1,
            }
            for k in keys
        ],
    )
    report = score.score(tmp_path / "0" / "refs", saved)
    assert report["tasks"]["short-gsm8k-boxed"]["candidate"]["score_pct"] == 100
    (directory / "test-00000-of-00002.jsonl").unlink()
    build("gsm8k", directory.parent, "--split", "test", error="incomplete shards")
    build("gsm8k", directory.parent, error="--split")


@pytest.mark.parametrize(
    ("dataset", "fields", "expected"),
    [
        ("math500", {"problem": "square?", "unique_id": "new"}, "\\boxed"),
        ("humaneval", {"task_id": "toy/1", "prompt": "def dummy():\n"}, "```python"),
        ("mbpp", {"text": "plain statement"}, "plain statement"),
        ("mbpp", {"prompt": "filtered statement"}, "filtered statement"),
        ("mt-bench", {"prompt": ["first", "not shown"]}, "first"),
        (
            "speed-bench",
            {"conversations": [{"role": "user", "content": "hello"}]},
            "hello",
        ),
    ],
)
def test_short_sources(tmp_path, build, dataset, fields, expected):
    path = tmp_path / "toy.jsonl.gz"
    with gzip.open(path, "wt") as stream:
        for item in (
            {"split": "train"},
            {
                "split": "test",
                "test_list": ["not shown"],
                "canonical_solution": "not shown",
                **fields,
            },
        ):
            stream.write(json.dumps(item) + "\n")
    (prompt,), _ = build(dataset, path, "--split", "test", "--limit", 1)
    assert expected in _text(prompt) and "not shown" not in _text(prompt)
    assert _text(prompt).endswith("direct" if dataset == "speed-bench" else "think")
    assert prompt["max_new"] == 4096
    build(dataset, path, refs=True, error="No scoring policy")


def test_mt_bench_turn_two_binds_history(tmp_path, build):
    obj = {
        "test": [
            {"question_id": 7, "turns": ["first", "second"], "reference": ["secret"]}
        ]
    }
    (one,), _ = build("mt-bench", obj, "--split", "test")
    prior = {
        "id": one["id"],
        "text": "<think>private</think>earlier",
        "request_sha256": request_fingerprint(request_body(one, 4096)),
    }
    path = _jsonl(tmp_path / "results.jsonl", prior)
    (two,), _ = build("mt-bench", obj, "--split", "test", "--mt-responses", path)
    assert _text(two) == "user:first\nassistant:earlier\nuser:second\nthink"
    obj["test"][0]["turns"][0] += " changed"
    build(
        "mt-bench",
        obj,
        "--split",
        "test",
        "--mt-responses",
        path,
        error="matching saved",
    )


@pytest.mark.parametrize(
    "dataset",
    [
        "longbench-v2",
        "longbench-v2-thinking",
        "longbench-v2-summary",
        "ruler-uuid",
        "ruler-tracking",
    ],
)
def test_context_lengths_and_generated_references(build, dataset):
    record = {
        "_id": "Q",
        "context": "An excerpt. " * 15000 + "DO NOT FIT",
        "question": "where?",
        "answer": "D",
        **{f"choice_{k}": "option-" + k for k in "ABCD"},
    }
    refs = dataset != "longbench-v2-summary"
    prompts, keys = build(
        dataset, [record], "--lengths", "8K", "16k", "32", "64K", "128K", refs=refs
    )
    again, _ = build(dataset, [record], "--lengths", "16K")
    assert prompts[1] == again[0]
    assert [len(p["input_ids"]) for p in prompts] == [8000, 16000, 32000, 64000, 126000]
    text = _text(prompts[0])
    assert "DO NOT FIT" not in text
    assert text.endswith("think" if dataset.endswith("thinking") else "direct")
    if dataset == "ruler-uuid":
        assert len(keys[0]["answers"]) == 20 and text.count("The UUID for") == 40
        assert keys[0]["answers"] == keys[-1]["answers"]
        assert all(v in text for v in keys[0]["answers"].values())
    elif dataset == "ruler-tracking":
        assert (
            keys[0]["answers"] == keys[-1]["answers"] and prompts[0]["max_new"] == 512
        )
        assert len(keys[0]["answers"]) == 6 and text.count(" = ") == 36
        for value, names in keys[0]["answers"].items():
            assert len(names) == 6
            prev = text.index(f"VAR {names[0]} = {value}.")
            for a, b in zip(names, names[1:]):
                prev = text.index(f"VAR {b} = VAR {a}.", prev)
    elif refs:
        assert (
            "Question: where?" in text and "D. option-D" in text and "quoting" in text
        )
        assert keys[0]["answer"] == "D"
        assert prompts[0]["max_new"] == (3072 if dataset.endswith("thinking") else 1024)
    else:
        assert "600 words" in text and "where?" not in text


def test_long_code_cut_and_repository_order(build):
    content = "begin\n" * 20 + "\n  hidden_next\nnever_prompted"
    source = {
        "repo": "fixture",
        "completion_file": {"filename": "pkg/f.py", "content": content},
        "repo_snapshot": {
            "filename": ["pkg/f.py", "pkg/a.py", "notes.md", "binary.bin", "large.py"],
            "content": [content, "helper", "notes", "binary", "z" * 12000],
        },
    }
    (p,), (ref,) = build("long-code-arena", source, refs=True)
    text = _text(p)
    assert text.index("notes.md") < text.index("helper") < text.index("begin\n")
    assert ref["answer"] == "hidden_next" and all(
        x not in text for x in ("hidden_next", "never_prompted", "binary", "large.py")
    )
    (small, large), _ = build("long-code-arena", source, "--lengths", "8K", "16K")
    assert small == p and "large.py" in _text(large)
    source["repo_snapshot"]["content"].pop()
    build("long-code-arena", source, error="parallel")


def test_ultrachat_uses_intact_histories(build):
    records = [
        {
            "prompt_id": str(i),
            "messages": [
                {"role": role, "content": f"{i}-{j}"}
                for j, role in enumerate(["user", "assistant"] * 2)
            ],
        }
        for i in range(4)
    ]
    (p,), _ = build("ultrachat", records, "--limit", 1)
    text = _text(p)
    assert text.count("assistant:") == 8 and text.count("user:") == 9
    assert "first question: " + text.splitlines()[0][5:] in text
    assert p["max_new"] == 1024


@pytest.mark.parametrize("dataset", ["swe-rebench", "apigen-mt", "browsecomp-plus"])
def test_agent_prefix_only(tmp_path, build, dataset):
    tools = _json(tmp_path / "tools.json", [{"name": "test_tool", "parameters": {}}])
    call = {"name": "test_tool", "arguments": '{"a": 1}'}
    if dataset == "apigen-mt":
        record = {
            "system": "Toy system",
            "conversations": [
                {"from": role, "value": text}
                for role, text in [
                    ("human", "hi"),
                    ("function_call", json.dumps(call)),
                    ("observation", "returned"),
                    ("gpt", "held-out"),
                ]
            ],
        }
    else:
        record = {
            "trajectory" if dataset == "swe-rebench" else "history": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"function": call}],
                },
                {"role": "tool", "content": "returned"},
                {"role": "assistant", "content": "held-out"},
            ]
        }
    (p,), _ = build(dataset, record, "--tools", tools)
    assert (
        "returned" in _text(p)
        and "test_tool" in _text(p)
        and "held-out" not in _text(p)
    )
    assert '"a": 1' in _text(p)


@pytest.mark.parametrize(
    ("dataset", "extra", "marker"),
    [
        ("mmvet", {"imagename": "img.jpg"}, "why?"),
        ("gqa", {"imageId": "img"}, "Explain"),
        ("vizwiz", {"image": "img.jpg"}, "Unanswerable"),
        ("mme", {"image": "img.jpg"}, "Explain"),
        (
            "scienceqa-img",
            {"image": "img.jpg", "hint": "clue", "choices": "['X', 'Y']"},
            "B. Y",
        ),
        ("textvqa", {"image_id": "img"}, "Explain"),
        ("chartqa", {"imgname": "img.jpg", "query": "table?"}, "table?"),
    ],
)
def test_single_images(tmp_path, build, dataset, extra, marker):
    _image(tmp_path / "img.jpg", 17)
    row = {"question": "why?", "answer": "hidden", **extra}
    (p,), _ = build(dataset, {"q": row} if dataset in ("mmvet", "gqa") else [row])
    assert marker in p["text"] and "hidden" not in p["text"] and _pixels(p) == [17]


def test_hr_tsv_base64_cycle(tmp_path, build):
    _image(tmp_path / "pic.png", 12)
    value = base64.b64encode((tmp_path / "pic.png").read_bytes()).decode()
    source = tmp_path / "set.tsv"
    source.write_text(
        "index\tcycle_category\tquestion\tA\tB\tC\tD\timage\n1\t1\tq\ta\tb\tc\td\tbad\n"
        + f"2\t0\tq\ta\tb\tc\td\t{value}\n"
    )
    (p,), _ = build("hr-bench", source)
    assert _pixels(p) == [12] and "D. d" in p["text"]


def test_arrow_image_join_and_page_slots(tmp_path, build):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    def embedded(i):
        filename = _image(tmp_path / f"{i}.png", i)
        return {"bytes": (tmp_path / filename).read_bytes(), "path": "unused.png"}

    file = tmp_path / "test.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [{"id": "a", "image": embedded(5)}, {"id": "b", "image": embedded(13)}]
        ),
        file,
    )
    (p,), _ = build(
        "gqa",
        [{"id": "Q", "imageId": "b", "question": "Which?"}],
        "--image-index",
        file,
    )
    assert _pixels(p) == [13]
    data = {
        "questionId": 23,
        "page_ids": "['p2', 'p1']",
        "image_1": embedded(15),
        "image_2": embedded(10),
        "image_3": None,
        "answers": "['gold', 'alt']",
        "question": "where?",
    }
    pq.write_table(pa.Table.from_pylist([data]), file)
    (p,), (ref,) = build("mp-docvqa", file, "--split", "test", refs=True)
    assert (
        _pixels(p) == [15, 10]
        and "gold" not in p["text"]
        and ref["answers"] == ["gold", "alt"]
    )


@pytest.mark.parametrize("source", ["mmlongbench-doc", "slidevqa", "longdocurl"])
def test_evidence_matches_document_and_file_base(tmp_path, build, source):
    slide = source == "slidevqa"
    names = []
    for i, (doc, page) in enumerate(
        [("other", 1), ("main", 0), ("main", 1), ("main", 2), ("next", 0)]
    ):
        filename = f"deck-{page+1}-1024.jpg" if slide else f"doc_page{page}.jpg"
        names.append(f"pages/{doc}/{filename}")
        _image(tmp_path / names[-1], i, (1440, 1440))
    row = {
        "id": 1,
        "doc_name": "main",
        "page_list": names,
        "ans_page_list": [1],
        "question": "Where?",
        "answer": "['hidden', 'answer']",
        "answer_format": "List",
    }
    (p,), (ref,) = build(source, row, "--lengths", "8k", refs=True)
    assert _pixels(p) == [1, 2, 3]
    assert "Document main (page 2)" in p["text"] and p["text"].index("Where?") > p[
        "text"
    ].rindex("image_pad")
    assert "hidden" not in p["text"] and ref["answer"] == ["hidden", "answer"]
    build(source, {**row, "doc_name": "next"}, error="Missing evidence")
    with pytest.raises(ValueError, match="Evidence span"):
        bench_sources._window([2000] * 4, [0, 3], 6000)


def test_govreport_prefix_and_reference(tmp_path, build):
    names = [_image(tmp_path / f"p{i}.png", i) for i in (9, 5, 7)] + ["not-needed.png"]
    row = {"image_list": names, "summary": [{"paragraphs": ["hidden", "gold"]}]}
    (p,), (ref,) = build("govreport", row, "--lengths", "8K", refs=True)
    assert _pixels(p) == [9, 5, 7] and p["max_new"] == 2048
    assert (
        "550" in p["text"]
        and "hidden" not in p["text"]
        and ref["answer"] == "hidden\ngold"
    )
    assert list(bench_sources.PAGE_COUNTS.values()) == [3, 6, 12, 25, 51]


def test_docvqa_draws_from_distinct_pages(tmp_path, build):
    records = [
        {
            "ucsf_document_id": i,
            "ucsf_document_page_no": 1,
            "question": f"q{i}?",
            "image": _image(tmp_path / f"{i}.png", i, (1024, 1024)),
            "answers": [f"a{i}"],
        }
        for i in range(8)
    ]
    rows, keys = build(
        "docvqa", records + records, "--seed", 18, "--lengths", "8k", "32k", refs=True
    )
    assert [len(set(_pixels(p))) for p in rows] == [6, 8]
    for p, k in zip(rows, keys):
        n = int(re.search(r"q(\d+)\?", p["text"])[1])
        assert n in _pixels(p) and k["answers"] == [f"a{n}"]
    again, _ = build("docvqa", records + records, "--seed", 18)
    assert rows[0] == again[0]


def test_frame_midpoints_and_subtitles(tmp_path, build):
    for i in range(8, 12):
        _image(tmp_path / "clip" / f"f{i}.png", i)
    record = {
        "videoID": "clip",
        "duration": "long",
        "question_id": "q",
        "question": "Which?",
        "options": "['A. cat', 'B. dog']",
        "answer": "hidden",
    }
    (p,), _ = build("video-mme", [{"duration": "short"}, record], "--frames", 2)
    assert (
        _pixels(p) == [9, 11] and "A. A." not in p["text"] and "hidden" not in p["text"]
    )
    subs = tmp_path / "subtitle" / "clip.srt"
    subs.parent.mkdir()
    subs.write_text(
        "1\n00:00:00,000 --> 00:00:00,500\nmiss\n\n2\n00:00:01,000 --> 00:00:03,000\n<i>once</i>\n\n3\n00:00:02,990 --> 00:00:03,100\nlast line\n"
    )
    meta = _json(tmp_path / "meta.json", {"clip": {"duration": 4, "frames": 4}})
    (after, before), _ = build(
        "video-mme-subtitles", [record, record], "--video-metadata", meta, "--frames", 2
    )
    assert after["text"].index("once") > after["text"].rindex("image_pad")
    assert (
        before["text"].index("once")
        < before["text"].index("image_pad")
        < before["text"].index("verbatim")
    )
    for r in (after, before):
        assert (
            r["text"].count("once") == 1
            and "miss" not in r["text"]
            and "last line" in r["text"]
            and "00:" not in r["text"]
        )
        assert r["max_new"] == 2048 and "Which?" not in r["text"]
    build("video-mme", record, "--frames", 5, error="only 4")
    build("video-mme-subtitles", record, "--frames", 2, error="duration_s")
    build("video-mme", record, error="--frames")


def test_other_frame_sources_preserve_explicit_order(tmp_path, build):
    names = [_image(tmp_path / f"{i}.png", i) for i in (2, 1)]
    for dataset, row in [
        ("vdc", {"video_name": "test.mp4", "detailed_caption": "hidden"}),
        ("lvbench", {"key": "k", "uid": 2, "question": "Q? A) a B) b"}),
    ]:
        (p,), _ = build(dataset, {**row, "frames": names}, "--frames", 2)
        assert _pixels(p) == [2, 1] and "hidden" not in p["text"]
        assert p["max_new"] == (2048 if dataset == "vdc" else 1024)


def test_mme_tree_and_rendered_document(tmp_path, build):
    root = tmp_path / "categories"
    for folder, sub, value in [("one", False, 1), ("two", True, 2)]:
        category = root / folder
        images = category / "images" if sub else category
        labels = category / "questions_answers_YN" if sub else category
        _image(images / "x.jpg", value)
        labels.mkdir(exist_ok=True)
        (labels / "x.txt").write_text("first?\tyes\nsecond?\tno\n")
    prompts, _ = build("mme", root)
    assert [_pixels(p)[0] for p in prompts] == [1, 1, 2, 2]
    assert all("\t" not in p["text"] for p in prompts)
    for i in (2, 1):
        _image(tmp_path / "report" / f"p{i:03d}.jpg", i)
    row = {
        "doc_id": "report.pdf",
        "question": "where?",
        "evidence_pages": "[2]",
        "answer_format": "Integer",
        "answer": 141,
    }
    (prompt,), (ref,) = build("mmlongbench-doc", row, refs=True)
    assert _pixels(prompt) == [1, 2] and ref["answer"] == "141"
    build("mmlongbench-doc", {**row, "evidence_pages": [0]}, error="one-based")


def test_agent_buckets_cut_before_whole_actions(build):
    record = {
        "tools": [{"name": "toy"}],
        "trajectory": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "intermediate"},
            {"role": "user", "content": "x" * 9000},
            {"role": "assistant", "content": "held-out"},
        ],
    }
    (small, large), _ = build("swe-rebench", record, "--lengths", "8K", "16K")
    assert "intermediate" not in _text(small)
    assert "intermediate" in _text(large) and "held-out" not in _text(large)


def test_container_split_label_and_ambiguous_page_ids(build, tmp_path):
    records = {"dataset_split": "val", "data": [{"question": "only val"}]}
    (p,), _ = build("gsm8k", records, "--split", "val")
    assert "only val" in _text(p)
    build("gsm8k", records, "--split", "test", error="container label")
    build(
        "docvqa", [{"ucsf_document_id": None, "question": "where"}], error="document ID"
    )


def test_nested_split_conflicts_are_not_silently_accepted(tmp_path):
    src = tmp_path / "mixed.json"
    for item in (
        {"test": {"dataset_split": "train", "data": [{"id": 1}]}},
        {"test": [{"split": "test", "dataset_split": "train", "id": 1}]},
        {"split": "test", "dataset_split": "train", "data": [{"id": 1}]},
    ):
        with pytest.raises(ValueError, match="split"):
            list(bench_sources.rows(_json(src, item), "test"))
    ok = {"test": {"split": "test", "data": [{"id": 2}]}}
    assert list(bench_sources.rows(_json(src, ok), "test")) == [{"id": 2}]


def test_serialized_document_answer_list_and_literal_override():
    answer = '["Paris","London"]'
    assert bench_sources._document_key({"answer": answer}) == {
        "answer_format": "List",
        "answer": ["Paris", "London"],
    }
    literal = {"answer_format": "String", "answer": answer}
    assert bench_sources._document_key(literal) == literal


def test_turn_one_requires_finished_thinking_and_uses_original_ids():
    decode = prepare_bench._field_after_thinking
    ids = list(map(ord, "reason</think>answer<|im_end|>"))
    assert decode({"output_ids": ids, "text": "reason only"}, Characters()) == "answer"
    for prior in (
        {"text": "thought"},
        {"text": "</think>done<think>"},
        {"text": "</think>answer", "finish": "length"},
        {"text": "</think>answer", "output_ids": [65]},
        {"output_ids": ids, "completion_tokens": 2},
    ):
        with pytest.raises(ValueError, match="turn-one"):
            decode(prior, Characters())


def test_pool_selection_is_disjoint_and_seeded():
    text = "x" * 700001
    records = [
        {"context": text, "_id": str(i), "domain": "Single-Document QA"}
        for i in range(50)
    ]

    def pick(dataset):
        return [r["_id"] for r in prepare_bench._paper_pool(dataset, records, 0)]

    assert pick("longbench-v2") == pick("longbench-v2-thinking")
    ids = [
        key
        for dataset in (
            "longbench-v2",
            "longbench-v2-summary",
            "ruler-uuid",
            "ruler-tracking",
        )
        for key in pick(dataset)
    ]
    assert len(set(ids)) == len(ids) == 40
    row = {"page_list": ["q/q_page0.png"], "doc_name": "q", "ans_page_list": [0]}
    selected = list(
        bench_sources.page_pool(
            "longdocurl", [{**row, "ans_page_list": []}, row, row], 0
        )
    )
    assert selected == [row]
    assert (
        len(
            list(
                bench_sources.page_pool(
                    "govreport", [{"image_list": ["a"] * n} for n in (49, 50, 51)], 0
                )
            )
        )
        == 2
    )


def test_local_tokenizer_and_multibyte_cut(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    raw = Tokenizer(models.BPE({ch: i for i, ch in enumerate(alphabet)}, []))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    template = (
        "{{messages[0].content}}\n{% if add_generation_prompt %}assistant:{% endif %}"
    )
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, chat_template=template)
    tok.save_pretrained(tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    path = _json(
        tmp_path / "local.json",
        {"context": "○" * 3500, "question": "Q?", **{f"choice_{k}": k for k in "ABCD"}},
    )
    output = tmp_path / "requests.jsonl"
    prepare_bench.main(
        [
            "--dataset",
            "longbench-v2",
            "--tokenizer",
            str(tmp_path),
            "--input",
            str(path),
            "--output",
            str(output),
        ]
    )
    (prompt,) = _read(output)
    decoded = tok.decode(prompt["input_ids"])
    assert len(prompt["input_ids"]) <= 8000 and decoded.endswith("assistant:")
    assert "○" in decoded and "\ufffd" not in decoded and "D. D" in decoded


def test_local_only_rejects_invalid_data_and_partial_output(tmp_path, build):
    root = tmp_path / "images"
    root.mkdir()
    _image(tmp_path / "out.png", 3)
    (root / "linked.png").symlink_to(tmp_path / "out.png")
    for name in [
        "../out.png",
        "linked.png",
        "https://invalid/image",
        "data:x",
        "/abs/path",
        "missing.png",
    ]:
        build(
            "mmvet",
            {"question": "Q?", "image": name},
            "--media-root",
            root,
            error="error:",
        )
    build(
        "scienceqa-img",
        {"image": "out.png", "question": "Q?", "choices": "[unknown(), 'b']"},
        error="choices list",
    )
    r = {"id": 1, "question": "q?", "answer": "3"}
    build("gsm8k", [r, r], refs=True, error="Duplicate prompt id")
    build("gsm8k", [r, {**r, "id": 2}], refs=True, error="duplicate rendered request")
    build(
        "gsm8k", [r, {"question": "<|assistant|>"}], refs=True, error="control tokens"
    )
    build("gsm8k", [r], "--split", "test", error="cannot verify")
    build("ruler-uuid", {"context": "tiny"}, "--lengths", "8k", "8K", error="distinct")
    build(
        "longbench-v2",
        {"question": "a" * 9000, "context": "x", **{f"choice_{k}": k for k in "ABCD"}},
        error="No room",
    )
    build("longbench-v2", [r], "--limit", 0, error="positive")
    build("gsm8k", [r], "--frames", 2, error="--frames")
    build("gsm8k", [r], "--output", tmp_path / "source.json", error="new output path")
