# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Build benchmark JSONL from local source tables and optional local media."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import string
from collections.abc import Iterable, Iterator, Sequence
from itertools import islice
from pathlib import Path, PurePosixPath
from typing import Any

from ..data._io import Row, json_rows, local_directory
from ..data.multimodal import _plain_text
from . import bench_sources as sources
from . import workloads
from .benchmark import request_body, request_fingerprint
from .workloads import _encode, _field, _messages, _render

_SHORT = {
    "gsm8k": "gsm8k-boxed",
    "math500": "math",
    "humaneval": "humaneval",
    "mbpp": "mbpp",
    "mt-bench": "mt-bench",
    "speed-bench": "speed-bench",
}
_DOCUMENTS = {
    "longbench-v2": "mcq",
    "longbench-v2-thinking": "mcq-thinking",
    "longbench-v2-summary": "summary",
    "ruler-uuid": "uuid",
    "ruler-tracking": "tracking",
}
_AGENTS = ("swe-rebench", "apigen-mt", "browsecomp-plus")
_LONG = {
    **_DOCUMENTS,
    "long-code-arena": "code",
    "ultrachat": "chat",
    **{s: s for s in _AGENTS},
}
_PAGES = {
    **dict.fromkeys(sources.DOC_QA, "qa"),
    "govreport": "summary",
    "mp-docvqa": "docvqa",
    "docvqa": "docvqa",
}
_DATASETS = {
    **{d: ("short", t) for d, t in _SHORT.items()},
    **{d: ("long", t) for d, t in _LONG.items()},
    **{d: ("pages", t) for d, t in _PAGES.items()},
    **{d: ("image", d) for d in sources.SINGLE},
    **{d: ("frames", d) for d in sources.VIDEO},
}
_BUDGET = {8: 8000, 16: 16000, 32: 32000, 64: 64000, 128: 126000}
_EXTENSIONS = (
    ".py",
    ".md",
    ".rst",
    ".txt",
    ".cfg",
    ".toml",
    ".yaml",
    ".yml",
    ".ini",
    ".sh",
    ".json",
)


def _object(value: Any, field: str) -> Row:
    if not isinstance(value, dict):
        raise ValueError(f"Expected a {field} object")
    return value


def _id(dataset: str, r: Row, index: int) -> str:
    if dataset == "mme":  # Two questions can share one question_id.
        return f"{dataset}-{index}"
    if dataset in ("video-mme-subtitles", "vdc"):
        value = sources.video_id(dataset, r)
    else:
        fields = (
            "_id",
            "question_id",
            "questionId",
            "task_id",
            "unique_id",
            "trajectory_id",
            "query_id",
            "uid",
            "prompt_id",
            "id",
            "index",
        )
        value = next((r[k] for k in fields if k in r), index)
    if (
        type(value) not in (str, int)
        or not str(value).strip()
        or not str(value).isprintable()
    ):
        raise ValueError("Expected a nonempty string or integer ID")
    return f"{dataset}-{value}"


def _case(key: str, ids: list[int], limit: int) -> Row:
    return {"id": key, "input_ids": ids, "max_new": limit}


def _user(text: str) -> Row:
    return {"role": "user", "content": _plain_text(text, "prompt")}


def _short(
    dataset: str, task: str, key: str, row: Row, tok: Any, responses: dict[str, Row]
) -> Row:
    thinking = dataset != "speed-bench"
    if dataset == "mt-bench":
        turns = sources.array(row.get("turns", row.get("prompt")), "turns")
        messages = [_user(turns[0])]
        if responses:
            first = _case(key, _encode(tok, _render(tok, messages, True)), 4096)
            prior = responses.get(key)
            if (
                len(turns) < 2
                or prior is None
                or prior.get("request_sha256")
                != request_fingerprint(request_body(first, 4096))
            ):
                raise ValueError(
                    "Expected a second turn and a matching saved turn-one completion"
                )
            # Use the actual previous answer, never the dataset's reference.
            text = _field_after_thinking(prior, tok)
            messages.extend([{"role": "assistant", "content": text}, _user(turns[1])])
            key += "@turn2"
    elif dataset == "speed-bench":
        messages = row.get("conversations", row.get("messages"))
        if messages is None:
            messages = [_user(_field(row, "prompt"))]
        else:
            messages = _messages({"messages": messages}, "long", "chat")
    elif dataset == "mbpp":
        messages = [_user(_field(row, "prompt" if "prompt" in row else "text"))]
    elif dataset == "math500":
        messages = _messages(
            {"question": _field(row, "problem")}, "short", "gsm8k-boxed"
        )
    else:
        messages = _messages(row, "short", task)
    return _case(key, _encode(tok, _render(tok, messages, thinking)), 4096)


def _field_after_thinking(prior: Row, tok: Any) -> str:
    # The opening tag may have been part of the template, not the response.
    # Some servers also strip both delimiters from the decoded text field.
    ids = prior.get("output_ids")
    if ids is not None:
        if (
            not isinstance(ids, list)
            or not ids
            or any(type(v) is not int or v < 0 for v in ids)
            or prior.get("completion_tokens", len(ids)) != len(ids)
        ):
            raise ValueError("Malformed turn-one output_ids")
        text = tok.decode(ids, skip_special_tokens=False)
    else:
        text = prior.get("text")
    if (
        not isinstance(text, str)
        or "</think>" not in text
        or prior.get("finish", "stop") != "stop"
    ):
        raise ValueError("Missing or unfinished turn-one answer")
    answer = text.rsplit("</think>", 1)[-1]
    if "<think>" in answer:
        raise ValueError("Missing or unfinished turn-one answer")
    return _plain_text(re.sub(r"<\|[^|>]*\|>", "", answer).strip(), "turn-one answer")


def _tracking(context: str, seed: int) -> Row:
    rng = random.Random(seed + 200)
    answers = {}
    pending = []
    used = set()
    for value in rng.sample(range(10000, 100000), 6):
        chain = []
        while len(chain) < 6:
            name = "".join(rng.choices(string.ascii_uppercase, k=5))
            if name not in used:
                chain.append(name)
                used.add(name)
        answers[str(value)] = chain
        pending.append(
            [f"VAR {chain[0]} = {value}."]
            + [f"VAR {b} = VAR {a}." for a, b in zip(chain, chain[1:])]
        )
    facts = []
    while pending:
        chain = rng.choice(pending)
        facts.append(chain.pop(0))
        if not chain:
            pending.remove(chain)
    body = workloads.insert_facts(context, facts, rng)
    prompt = (
        f"Read the assignments in the text.\n\n<text>\n{body}\n</text>\n\n"
        f"For each value ({', '.join(answers)}), list every variable assigned that value, "
        "including indirect assignments. Use one line per value: value: VARIABLE, VARIABLE, ..."
    )
    return {"prompt": prompt, "answers": answers}


def _document(
    tok: Any, row: Row, task: str, seed: int, lengths: Sequence[int], key: str
) -> Iterator[tuple[Row, Row]]:
    context = _field(row, "context")
    thinking = task == "mcq-thinking"
    limit = 3072 if thinking else 512 if task == "tracking" else 1024
    tokens = _encode(tok, context)
    for k in lengths:
        # Rebuild the *entire* task on a shorter source prefix on overflow. In
        # particular, never slice off choices, assignments or generation syntax.
        budget = _BUDGET[k]
        n = min(budget, len(tokens))
        while True:
            if n <= 0:
                raise ValueError(f"No room for source context at {k}K")
            prefix = (
                context
                if n == len(tokens)
                else tok.decode(tokens[:n], clean_up_tokenization_spaces=False).rstrip(
                    "\ufffd"
                )
            )
            if not prefix.strip():
                raise ValueError(f"No readable source context at {k}K")
            source = {**row, "context": prefix}
            if task == "uuid":
                source = workloads._uuid_case(source, seed)
            elif task == "tracking":
                source = _tracking(prefix, seed)
            if task == "summary":
                messages = [
                    _user(
                        f"<text>\n{prefix}\n</text>\n\nSummarize this excerpt in about 600 words. Cover events, names and figures in order."
                    )
                ]
            else:
                messages = _messages(source, "long", task)
            ids = _encode(tok, _render(tok, messages, thinking))
            if len(ids) <= budget:
                yield _case(f"{key}@{k}k", ids, limit), source
                break
            n -= len(ids) - budget


def _snapshot(row: Row) -> tuple[str, str, list[tuple[str, str]]]:
    target = _object(row.get("completion_file"), "completion_file")
    name, content = _field(target, "filename"), _field(target, "content")
    snapshot = _object(row.get("repo_snapshot"), "repo_snapshot")
    names, contents = snapshot.get("filename"), snapshot.get("content")
    if (
        not isinstance(names, list)
        or not isinstance(contents, list)
        or len(names) != len(contents)
    ):
        raise ValueError("Expected parallel repo_snapshot filename/content arrays")
    files = []
    for path, text in zip(names, contents):
        if not isinstance(path, str) or not isinstance(text, str):
            raise ValueError("Expected text repository entries")
        # A snapshot may repeat the target under a relative path alias.
        if PurePosixPath(path) == PurePosixPath(name) or text == content:
            continue
        if path.endswith(_EXTENSIONS) and 0 < len(text) < 60000:
            files.append((path, text))
    return name, content, files


def _code(
    tok: Any, row: Row, key: str, lengths: Sequence[int]
) -> Iterator[tuple[Row, Row]]:
    repo = _field(row, "repo")
    name, content, files = _snapshot(row)
    lines = content.split("\n")
    cut = max(20, 2 * len(lines) // 5)
    prefix, answer = "\n".join(lines[:cut]) + "\n", "\n".join(lines[cut:])
    if not answer.strip():
        raise ValueError("Completion file has no continuation after the line cut")
    directory = PurePosixPath(name).parent.parts

    def relevance(item: tuple[str, str]) -> tuple:
        path, body = item
        common = 0
        for a, b in zip(directory, PurePosixPath(path).parent.parts):
            if a != b:
                break
            common += 1
        return not path.endswith(".py"), -common, len(body), path

    def render(chunks: list[str]) -> list[int]:
        prompt = (
            f"Python repository: {repo}\n\n"
            + "".join(reversed(chunks))
            + f"# file: {name} (beginning)\n{prefix}\nContinue this file exactly where it stops. Return only code."
        )
        return _encode(tok, _render(tok, [_user(prompt)], False))

    fixed = render([])
    candidates = []
    total = 0
    for path, text in sorted(files, key=relevance):
        chunk = f"# file: {path}\n{text}\n\n"
        size = len(_encode(tok, chunk))
        candidates.append((chunk, size))
        total += size
        # Bound candidate work independently of which buckets were requested.
        if total > _BUDGET[128] + 4000:
            break
    for k in lengths:
        room = _BUDGET[k] - len(fixed)
        if room < 0:
            raise ValueError(f"Completion prefix alone exceeds {k}K")
        keep = []
        for chunk, size in candidates:
            if size <= room:
                keep.append(chunk)
                room -= size
        ids = render(keep)
        while len(ids) > _BUDGET[k]:
            keep.pop()
            ids = render(keep)
        yield _case(f"{key}@{k}k", ids, 1024), {"answer": answer}


def _chat(
    tok: Any,
    records: Iterable[Row],
    lengths: Sequence[int],
    seed: int,
    limit: int | None,
) -> Iterator[tuple[Row, Row]]:
    conversations = []
    for i, r in enumerate(records):
        turns = r.get("messages")
        if not isinstance(turns, list) or len(turns) % 2:
            raise ValueError(
                f"UltraChat record {i + 1}: expected complete user/assistant pairs"
            )
        if len(turns) >= 4:
            history = _messages({"messages": turns + [_user("end")]}, "long", "chat")[
                :-1
            ]
            conversations.append((_id("ultrachat", r, i), history))
    random.Random(seed + 3).shuffle(conversations)
    count = min(len(conversations), limit if limit is not None else 10)
    pool = conversations[count:]
    sizes = {}
    for i, (key, anchor) in enumerate(conversations[:count]):
        opening = anchor[0]["content"][:400]
        final = _user(
            f"Return to my first question: {opening}\nExpand on your original answer, correcting it and adding examples."
        )
        order = random.Random(seed + 300 + i).sample(
            range(len(pool)), min(len(pool), 600)
        )
        for k in lengths:
            budget = _BUDGET[k]
            history = anchor.copy()
            used = len(_encode(tok, _render(tok, history + [final], False)))
            if used > budget:
                raise ValueError(f"Opening conversation exceeds {k}K")
            boundaries = []
            for j in order:
                if budget - used < 300:
                    break
                turns = pool[j][1]
                if j not in sizes:
                    sizes[j] = len(
                        _encode(
                            tok,
                            tok.apply_chat_template(
                                turns,
                                tokenize=False,
                                add_generation_prompt=False,
                                enable_thinking=False,
                            ),
                        )
                    )
                if used + sizes[j] <= budget:
                    boundaries.append(len(history))
                    history.extend(turns)
                    used += sizes[j]
            ids = _encode(tok, _render(tok, history + [final], False))
            while len(ids) > budget:
                del history[boundaries.pop() :]
                ids = _encode(tok, _render(tok, history + [final], False))
            yield _case(f"{key}@{k}k", ids, 1024), {}


def _call(obj: Any) -> Row:
    raw = _object(obj, "function call")
    function = _object(raw.get("function", raw), "function")
    args = function.get("arguments")
    if args is None:
        args = {}
    elif isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {"input": args}
    return {
        "type": "function",
        "function": {
            "name": _field(function, "name"),
            "arguments": _object(args, "arguments"),
        },
    }


def _agent(
    tok: Any,
    dataset: str,
    row: Row,
    key: str,
    lengths: Sequence[int],
    default_tools: Any,
) -> Iterator[tuple[Row, Row]]:
    tools = row.get("tools", default_tools)
    if isinstance(tools, str):
        tools = json.loads(tools)
    definitions = []
    for tool in sources.array(tools, "tools (or supply --tools)"):
        tool = _object(tool, "tool")
        function = _object(tool.get("function", tool), "tool definition")
        _field(function, "name")
        definitions.append({"type": "function", "function": function})
    history = []
    if dataset == "apigen-mt":
        history.append({"role": "system", "content": _field(row, "system")})
        for turn in sources.array(row.get("conversations"), "conversations"):
            turn = _object(turn, "turn")
            src, value = _field(turn, "from"), _field(turn, "value")
            if src == "function_call":
                call = _call(json.loads(value))
                if "tool_calls" in history[-1]:
                    history[-1]["tool_calls"].append(call)
                else:
                    history.append(
                        {"role": "assistant", "content": "", "tool_calls": [call]}
                    )
            else:
                role = {"human": "user", "gpt": "assistant", "observation": "tool"}.get(
                    src
                )
                if not role:
                    raise ValueError("Unknown conversation role")
                history.append({"role": role, "content": value})
    else:
        field = "trajectory" if dataset == "swe-rebench" else "history"
        for turn in sources.array(row.get(field), field):
            turn = _object(turn, "message")
            role = _field(turn, "role")
            if role not in ("system", "user", "assistant", "tool"):
                raise ValueError("Unknown trajectory role")
            content = turn.get("content")
            if content is not None and not isinstance(content, str):
                raise ValueError("Expected plain trajectory message content")
            message = {"role": role, "content": content or ""}
            if role == "assistant" and turn.get("tool_calls"):
                message["tool_calls"] = [
                    _call(c) for c in sources.array(turn["tool_calls"], "tool_calls")
                ]
            if role == "tool" and turn.get("name"):
                message["name"] = _field(turn, "name")
            history.append(message)
    # Treat all schemas, arguments and observations as data. Withhold the next
    # assistant action and everything after it, including any tool results.
    _plain_text(json.dumps([definitions, history], ensure_ascii=False), "trajectory")
    cuts = [
        i
        for i, turn in enumerate(history)
        if i
        and turn["role"] == "assistant"
        and history[i - 1]["role"] in ("tool", "user")
    ]
    # Search whole-turn boundaries instead of repeatedly tokenizing a long
    # trajectory one action shorter at a time. Only emit a measured prefix.
    for k in lengths:
        lo, hi = 0, len(cuts)
        selected = None
        while lo < hi:
            mid = (lo + hi) // 2
            text = tok.apply_chat_template(
                history[: cuts[mid]],
                tools=definitions,
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=False,
            )
            ids = _encode(tok, text)
            if len(ids) <= _BUDGET[k]:
                selected = ids
                lo = mid + 1
            else:
                hi = mid
        if selected is None:
            raise ValueError(f"No assistant boundary fits {k}K")
        yield _case(f"{key}@{k}k", selected, 1024), {}


def _paper_pool(dataset: str, records: Iterable[Row], seed: int) -> Iterator[Row]:
    if dataset in _PAGES:
        yield from sources.page_pool(dataset, records, seed)
        return
    if dataset == "long-code-arena":
        seen = set()
        for row in records:
            repo = _field(row, "repo")
            if repo not in seen:
                _, content, files = _snapshot(row)
                if (
                    6000 <= len(content) <= 30000
                    and sum(len(text) for _, text in files) >= 600000
                ):
                    seen.add(repo)
                    yield row
                    if len(seen) == 10:
                        return
        return
    pool = [
        r
        for r in records
        if len(_field(r, "context")) > 700000
        and _field(r, "domain") != "Code Repository Understanding"
    ]
    ordered = pool.copy()
    random.Random(seed).shuffle(ordered)
    if dataset.startswith("longbench-v2"):
        yield from ordered[10:20] if dataset.endswith("summary") else ordered[:10]
    else:
        used = {_field(r, "_id") for r in ordered[:20]}
        hay = [
            r
            for r in pool
            if _field(r, "_id") not in used
            and r["domain"] in ("Single-Document QA", "Multi-Document QA")
        ]
        random.Random(seed + 1).shuffle(hay)
        yield from hay[:10] if dataset == "ruler-uuid" else hay[10:20]


def _eligible(dataset: str, records: Iterable[Row]) -> Iterator[Row]:
    seen = set()
    for row in records:
        if dataset == "hr-bench" and str(row.get("cycle_category", 0)) != "0":
            continue
        if dataset == "scienceqa-img" and row.get("image") is None:
            continue
        if dataset.startswith("video-mme") and _field(row, "duration") != "long":
            continue
        if dataset == "video-mme-subtitles":
            video = sources.video_id(dataset, row)
            if video in seen:
                continue
            seen.add(video)
        yield row


def _cases(args: argparse.Namespace, tok: Any) -> Iterator[tuple[Row, Row]]:
    dataset = args.dataset
    root = args.media_root or (args.input if args.input.is_dir() else args.input.parent)
    if dataset == "mme" and args.input.is_dir() and args.split is None:
        if args.media_root:
            raise ValueError("MME category trees already specify their image root")
        records = sources.mme_tree(args.input)
    else:
        records = _eligible(dataset, sources.rows(args.input, args.split))
    if args.paper_pool:
        records = _paper_pool(dataset, records, args.seed)
    if dataset == "docvqa":
        yield from sources.docvqa_cases(
            records,
            root,
            args.lengths,
            args.seed,
            args.limit or 1,
            bool(args.references),
        )
        return
    if dataset == "ultrachat":
        yield from _chat(tok, records, args.lengths, args.seed, args.limit)
        return
    records = islice(records, args.limit)
    if args.image_index:
        questions = list(records)
        sources.gqa_images(questions, args.image_index, args.image_split)
        records = iter(questions)
    responses = {}
    if args.mt_responses:
        for prior in json_rows([args.mt_responses]):
            rid = _field(prior, "id")
            if rid in responses:
                raise ValueError("Duplicate turn-one completion")
            responses[rid] = prior
        if not responses:
            raise ValueError("Empty turn-one completion file")
    metadata = (
        _object(
            json.loads(args.video_metadata.read_text(encoding="utf-8")),
            "video metadata",
        )
        if args.video_metadata
        else {}
    )
    tools = json.loads(args.tools.read_text(encoding="utf-8")) if args.tools else None
    for i, row in enumerate(records):
        try:
            key = _id(dataset, row, i)
            if dataset in _SHORT:
                yield _short(dataset, args.task, key, row, tok, responses), row
            elif dataset in _DOCUMENTS:
                yield from _document(
                    tok, row, args.task, args.seed + i, args.lengths, key
                )
            elif dataset == "long-code-arena":
                yield from _code(tok, row, key, args.lengths)
            elif dataset in _AGENTS:
                yield from _agent(tok, dataset, row, key, args.lengths, tools)
            elif dataset in sources.SINGLE:
                yield sources.single_image(dataset, key, row, root), {}
            elif dataset in sources.VIDEO:
                yield from sources.video_cases(
                    dataset, key, row, root, args.frames, args.subtitle_order, metadata
                )
            elif dataset == "mp-docvqa":
                yield sources.mp_doc(key, row, root, bool(args.references))
            else:
                yield from sources.document_cases(
                    dataset, key, row, root, args.lengths, bool(args.references)
                )
        except (ValueError, OSError) as exc:
            raise ValueError(f"{dataset}, selected record {i + 1}: {exc}") from exc


def _bucket(value: str) -> int:
    k = int(value.lower().removesuffix("k"))
    if k not in _BUDGET:
        raise argparse.ArgumentTypeError("Choose 8K, 16K, 32K, 64K or 128K")
    return k


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dataset", choices=sorted(_DATASETS), required=True)
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Local source file or directory of split shards",
    )
    parser.add_argument("--split", help="Exact split label or shard prefix")
    parser.add_argument(
        "--tokenizer", type=local_directory, help="Local chat tokenizer for text only"
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Eligible inputs before length expansion; DocVQA: draws per length",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--lengths",
        type=_bucket,
        nargs="+",
        metavar="K",
        help="Nominal buckets, e.g. 8K 32K 128K",
    )
    parser.add_argument(
        "--paper-pool",
        action="store_true",
        help="Apply the long-document or repository pool filters",
    )
    parser.add_argument(
        "--mt-responses",
        type=Path,
        help="Build MT-Bench turn two from saved turn-one results",
    )
    parser.add_argument(
        "--tools", type=Path, help="Local JSON tool definitions for agent histories"
    )
    parser.add_argument(
        "--media-root", type=local_directory, help="Root for relative media paths"
    )
    parser.add_argument(
        "--image-index",
        type=Path,
        help="GQA image table or shard directory keyed by id",
    )
    parser.add_argument("--image-split", help="Separate split for the GQA image table")
    parser.add_argument(
        "--frames",
        type=int,
        help="Required for video: ordered image proxy, not native video",
    )
    parser.add_argument(
        "--video-metadata",
        type=Path,
        help="Local JSON videoID to duration and frame count",
    )
    parser.add_argument("--subtitle-order", choices=("before", "after", "both"))
    parser.add_argument(
        "--output", type=Path, required=True, help="New benchmark prompts JSONL"
    )
    parser.add_argument("--manifest", type=Path, help="New request inventory JSON")
    parser.add_argument(
        "--references", type=Path, help="New private scoring JSONL for supported tasks"
    )
    args = parser.parse_args(argv)
    d = args.dataset
    args.family, args.task = _DATASETS[d]
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if (args.tokenizer is not None) != (d in _SHORT or d in _LONG):
        parser.error(
            "Use --tokenizer for text tasks only; it is required for those tasks"
        )
    if (args.frames is not None) != (d in sources.VIDEO) or (
        args.frames is not None and args.frames < 1
    ):
        parser.error(
            "Video proxies require a positive --frames; omit it for other datasets"
        )
    if args.paper_pool and d not in (
        *_DOCUMENTS,
        *sources.DOC_QA,
        "govreport",
        "long-code-arena",
    ):
        parser.error(
            "--paper-pool needs LongBench v2, RULER, Long Code Arena or MMLongBench K128 lists"
        )
    if args.mt_responses and d != "mt-bench":
        parser.error("--mt-responses requires mt-bench")
    if args.tools and d not in _AGENTS:
        parser.error("--tools is only for agent histories")
    if args.image_split and not args.image_index:
        parser.error("--image-split requires --image-index")
    if args.image_index and (d != "gqa" or args.media_root):
        parser.error("Use --image-index for gqa instead of --media-root")
    if args.media_root and args.tokenizer:
        parser.error("Text tasks do not use --media-root")
    if d == "video-mme-subtitles":
        args.subtitle_order = args.subtitle_order or "both"
    elif args.subtitle_order or args.video_metadata:
        parser.error("Subtitle options require video-mme-subtitles")
    if d in _LONG or d in _PAGES and d != "mp-docvqa":
        args.lengths = args.lengths or ([8] if d in _LONG or d == "docvqa" else [128])
        if len(set(args.lengths)) != len(args.lengths):
            parser.error("Use distinct lengths")
    elif args.lengths:
        parser.error(
            "--lengths only applies to long text, DocVQA and MMLongBench page sets"
        )
    try:
        tokenizer = workloads._tokenizer(args.tokenizer) if args.tokenizer else None
        workloads.write_cases(args, _cases(args, tokenizer))
    except (ValueError, OSError, ImportError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
