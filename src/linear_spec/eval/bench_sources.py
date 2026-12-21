# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Local benchmark source readers and image, document and frame adapters."""

from __future__ import annotations

import ast
import base64
import csv
import gzip
import json
import math
import random
import re
from bisect import bisect_left
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

from ..data import multimodal
from ..data._io import Row
from .workloads import _field, fit_image, page_row

SINGLE = (
    "mmvet",
    "gqa",
    "vizwiz",
    "mme",
    "hr-bench",
    "scienceqa-img",
    "textvqa",
    "chartqa",
)
DOC_QA = ("mmlongbench-doc", "longdocurl", "slidevqa")
VIDEO = ("video-mme", "video-mme-subtitles", "lvbench", "vdc")
PAGE_COUNTS = {8: 3, 16: 6, 32: 12, 64: 25, 128: 51}
_SUFFIX = r"\.(?:jsonl?(?:\.gz)?|parquet|tsv)"
_SHARD = r"(?:-(\d+)-of-(\d+))?" + _SUFFIX


def _inside(root: Path, name: str) -> Path:
    """Dataset-controlled paths must stay below the caller's local root."""
    if (
        not isinstance(name, str)
        or not name.strip()
        or any(c in name for c in (":", "\\", "\0"))
    ):
        raise ValueError("Expected a relative local media path")
    if Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("Expected a relative path without '..'")
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Path leaves the local root")
    return path


def _file(root: Path, name: str) -> Path:
    path = _inside(root, name)
    if not path.is_file():
        raise ValueError(f"Expected a local file: {path}")
    return path


def _files(path: Path, split: str | None) -> list[Path]:
    if split is not None and not re.fullmatch(r"[\w][\w.-]*", split):
        raise ValueError("Invalid split name")
    if path.is_file():
        return [path]
    if not path.is_dir() or not split:
        raise ValueError("Supply a local file, or a directory with --split")
    # Never concatenate unrelated splits, duplicate formats or partial shard sets.
    pattern = re.compile(re.escape(split) + _SHARD)
    matches = []
    for directory in (path, _inside(path, "data")):
        if directory.is_dir():
            for entry in sorted(directory.iterdir()):
                if match := pattern.fullmatch(entry.name):
                    matches.append((_file(directory, entry.name), match.groups()))
    if not matches:
        raise ValueError(f"No files for split {split!r} in {path}")
    if len(matches) == 1 and matches[0][1][0] is None:
        return [matches[0][0]]
    if (
        len({p.parent for p, _ in matches}) != 1
        or len({tuple(p.suffixes) for p, _ in matches}) != 1
        or any(total is None or int(total) != len(matches) for _, (_, total) in matches)
    ):
        raise ValueError("Ambiguous split or incomplete shards")
    matches.sort(key=lambda pair: int(pair[1][0]))
    if any(int(numbers[0]) != i for i, (_, numbers) in enumerate(matches)):
        raise ValueError("Missing or duplicate shard number")
    return [p for p, _ in matches]


def _split_label(record: Row) -> str | None:
    label = record.get("split")
    alternate = record.get("dataset_split")
    if alternate is not None and label is not None and alternate != label:
        raise ValueError("Conflicting split and dataset_split fields")
    return alternate if label is None else label


def _json_items(obj: Any, split: str | None) -> Iterator[Row]:
    if split and isinstance(obj, dict) and isinstance(obj.get(split), (list, dict)):
        nested = obj[split]
        if isinstance(nested, dict) and isinstance(nested.get("data"), list):
            label = _split_label(nested)
            if label is not None and label != split:
                raise ValueError(
                    "Requested split conflicts with the JSON container label"
                )
        yield from _json_items(nested, None)
    elif isinstance(obj, list):
        yield from obj
    elif isinstance(obj, dict) and isinstance(obj.get("data"), list):
        yield from obj["data"]
    elif (
        isinstance(obj, dict) and obj and all(isinstance(r, dict) for r in obj.values())
    ):
        # MM-Vet and GQA also distribute maps keyed by question ID.
        for key, row in obj.items():
            yield {"id": key, **row}
    else:
        yield obj


def _read(path: Path, split: str | None) -> Iterator[tuple[Row, bool]]:
    if path.suffix == ".parquet":
        # Use the already installed Arrow reader, not a dataset script or a URI.
        import pyarrow.parquet as pq

        with path.open("rb") as stream:
            for batch in pq.ParquetFile(stream).iter_batches(
                batch_size=4, use_threads=False
            ):
                for row in batch.to_pylist():
                    yield row, False
        return
    if not re.fullmatch(r".+" + _SUFFIX, path.name):
        raise ValueError(f"Unsupported input format: {path.name}")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        if path.name.removesuffix(".gz").endswith(".jsonl"):
            for line_no, line in enumerate(stream, 1):
                if line.strip():
                    try:
                        yield json.loads(line), False
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{path}:{line_no}: {exc}") from exc
        elif path.suffix == ".tsv":
            # A base64 HR-Bench image can exceed csv's default 128 KiB field.
            reader = csv.DictReader(stream, delimiter="\t")
            while True:
                previous = csv.field_size_limit(128 * 1024 * 1024)
                try:
                    item = next(reader, None)
                finally:
                    csv.field_size_limit(previous)
                if item is None:
                    break
                yield item, False
        else:
            obj = json.load(stream)
            if split and isinstance(obj, dict) and isinstance(obj.get("data"), list):
                label = _split_label(obj)
                if label is not None:
                    if label != split:
                        raise ValueError(
                            "Requested split conflicts with the JSON container label"
                        )
                    obj = {split: obj["data"]}
            labeled = (
                isinstance(obj, dict)
                and split is not None
                and isinstance(obj.get(split), (list, dict))
            )
            for row in _json_items(obj, split):
                yield row, labeled


def rows(path: Path, split: str | None = None) -> Iterator[Row]:
    """Stream one file or a complete split of numbered files, in source order."""
    for source in _files(path, split):
        named = split and re.fullmatch(re.escape(split) + _SHARD, source.name)
        for i, (row, labeled) in enumerate(_read(source, split), 1):
            if not isinstance(row, dict):
                raise ValueError(f"{source}, record {i}: expected an object")
            if split is not None:
                label = _split_label(row)
                if label is None and not (named or labeled):
                    raise ValueError(
                        f"{source}, record {i}: cannot verify --split; omit it for a preselected file"
                    )
                if label is not None and label != split:
                    continue
            yield row


def array(value: Any, field: str) -> list:
    """Some table exports store flat arrays as quoted list literals, not JSON."""
    if isinstance(value, str) and len(value) <= 1_000_000:
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            # Accept only a list of constants. Never evaluate expressions or calls.
            try:
                node = ast.parse(value.strip(), mode="eval").body
            except (SyntaxError, RecursionError, ValueError):
                node = None
            if isinstance(node, ast.List) and all(
                isinstance(item, ast.Constant) for item in node.elts
            ):
                value = [item.value for item in node.elts]
    if not isinstance(value, list) or not value:
        raise ValueError(f"Expected a nonempty {field} list")
    return value


def _image(root: Path, obj: Any) -> bytes:
    if isinstance(obj, dict):
        obj = obj.get("bytes") or obj.get("path")
    if isinstance(obj, bytes):
        return obj
    return _file(root, obj).read_bytes()


def _choices(values: Any, *, labeled: bool = False) -> str:
    options = array(values, "choices")
    if not 2 <= len(options) <= 26:
        raise ValueError("Expected 2 to 26 choices")
    lines = []
    for letter, option in zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", options):
        text = multimodal._plain_text(option, "choice")
        if not labeled or not re.match(rf"^\(?{letter}[.):]\s*", text):
            text = f"{letter}. {text}"
        lines.append(text)
    return "\n".join(lines)


def mme_tree(root: Path) -> Iterator[Row]:
    """Read category/{images,questions_answers_YN} or flat category pairs."""
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        category = _inside(root, child.name)
        separate = category / "questions_answers_YN"
        if separate.is_dir():
            questions = _inside(root, f"{child.name}/questions_answers_YN")
            images = _inside(root, f"{child.name}/images")
        else:
            questions = images = category
        for entry in sorted(questions.iterdir()):
            if entry.suffix != ".txt":
                continue
            path = _file(questions, entry.name)
            matches = [
                images / (entry.stem + ext)
                for ext in (".png", ".jpeg", ".jpg")
                if (images / (entry.stem + ext)).is_file()
            ]
            if len(matches) != 1:
                raise ValueError(f"Expected one matching MME image for {entry.name}")
            image = matches[0].relative_to(root.resolve()).as_posix()
            for i, line in enumerate(
                path.read_text(encoding="utf-8-sig").splitlines(), 1
            ):
                if not line.strip():
                    continue
                fields = line.split("\t")
                if len(fields) != 2 or fields[1].strip().lower() not in ("yes", "no"):
                    raise ValueError(f"{path}:{i}: expected question, tab, yes/no")
                yield {"image": image, "question": fields[0]}


def gqa_images(questions: Sequence[Row], index: Path, split: str | None) -> None:
    """Join separate question/image tables without retaining unrelated images."""
    wanted = {_field(r, "imageId") for r in questions}
    found = {}
    root = index if index.is_dir() else index.parent
    for entry in rows(index, split):
        key = _field(entry, "id")
        if key in wanted:
            if key in found:
                raise ValueError(f"Duplicate GQA image id: {key}")
            found[key] = _image(root, entry.get("image"))
    for r in questions:
        if r["imageId"] not in found:
            raise ValueError(f"Missing GQA image: {r['imageId']}")
        r["image"] = found[r["imageId"]]


def single_image(dataset: str, key: str, row: Row, root: Path) -> Row:
    query = _field(
        row, "query" if dataset == "chartqa" and "query" in row else "question"
    )
    media = row.get("image")
    if dataset == "mmvet":
        media = row.get("imagename", media)
    elif dataset in ("scienceqa-img", "hr-bench"):
        if dataset == "scienceqa-img":
            if row.get("hint"):
                query = f"Context: {_field(row, 'hint')}\n{query}"
            options = row.get("choices")
        else:
            options = [_field(row, c) for c in "ABCD"]
            if isinstance(media, str) and not media.lower().endswith(
                (".jpg", ".jpeg", ".png")
            ):
                media = base64.b64decode(media, validate=True)
        query += (
            f"\n{_choices(options)}\nGive the letter of your choice and explain it."
        )
    else:
        if dataset == "chartqa":
            media = row.get("imgname", media)
        if dataset in ("textvqa", "gqa") and media is None:
            field = "image_id" if dataset == "textvqa" else "imageId"
            media = _field(row, field) + ".jpg"
        if dataset == "vizwiz":
            query += (
                "\nIf the image does not give enough information, say 'Unanswerable'."
            )
        query += "\nExplain your reasoning."
    data, _ = fit_image(_image(root, media), 16384 if dataset == "hr-bench" else 1024)
    return {**multimodal.benchmark_row(key, query, [data]), "max_new": 1024}


def _document_key(row: Row) -> Row:
    value = row.get("answer")
    fmt = row.get("answer_format")
    if not fmt:
        if (
            isinstance(value, str)
            and value.strip().startswith("[")
            and value.strip().endswith("]")
        ):
            value = array(value, "answer")
        fmt = "List" if isinstance(value, list) else "String"
    if fmt == "List":
        value = [_answer_string(v) for v in array(value, "answer")]
    elif fmt == "None" and value is None:
        value = "not answerable"
    else:
        value = _answer_string(value)
    return {"answer": value, "answer_format": fmt}


def _answer_string(value: Any) -> str:
    if type(value) in (int, float) and math.isfinite(value):
        return str(value)
    if not isinstance(value, str):
        raise ValueError("Expected a string or numeric document answer")
    return value


def _window(costs: Sequence[int], evidence: list[int], budget: int) -> range:
    """Grow a contiguous interval, never silently dropping an evidence page."""
    lo, hi = min(evidence), max(evidence) + 1
    room = budget - sum(costs[lo:hi])
    if room < 0:
        raise ValueError(
            "Evidence span exceeds the page budget; choose a larger length"
        )
    right = True
    while True:
        left_ok = lo > 0 and costs[lo - 1] <= room
        right_ok = hi < len(costs) and costs[hi] <= room
        if right_ok and (right or not left_ok):
            room -= costs[hi]
            hi += 1
        elif left_ok:
            lo -= 1
            room -= costs[lo]
        else:
            return range(lo, hi)
        right = not right


def document_cases(
    dataset: str,
    key: str,
    row: Row,
    root: Path,
    lengths: Sequence[int],
    references: bool,
) -> Iterator[tuple[Row, Row]]:
    if dataset == "govreport":
        names = array(row.get("image_list"), "image_list")
        count = PAGE_COUNTS[max(lengths)]
        pages = [
            fit_image(_image(root, p), 2464, upscale=True)[0] for p in names[:count]
        ]
        summary = row.get("summary")
        if references and isinstance(summary, list):
            paragraphs = []
            for section in summary:
                if not isinstance(section, dict):
                    raise ValueError("Expected summary sections with paragraphs")
                paragraphs.extend(
                    _answer_string(p)
                    for p in array(section.get("paragraphs"), "paragraphs")
                )
            summary = "\n".join(paragraphs)
        for k in lengths:
            yield page_row(f"{key}@{k}k", row, pages[: PAGE_COUNTS[k]], "summary"), {
                "answer": summary
            }
        return

    if dataset == "mmlongbench-doc" and "page_list" not in row:
        names, labels, positions = _rendered_doc(row, root)
        cap = 1024
    else:
        names, labels, positions = _page_list(row)
        cap = 2464
    if not positions:
        raise ValueError("Missing evidence pages for doc_name in page_list")
    pages, costs = zip(*(fit_image(_image(root, name), cap) for name in names))
    gold = _document_key(row) if references else {}
    for k in lengths:
        keep = _window(costs, positions, k * 1024 - 1500)
        yield page_row(
            f"{key}@{k}k",
            row,
            [pages[i] for i in keep],
            "qa",
            labels=[labels[i] for i in keep],
        ), gold


def _rendered_doc(row: Row, root: Path) -> tuple[list[str], list[str], list[int]]:
    """MMLongBench-Doc's original one-based annotations, not the K128 lists."""
    doc = _field(row, "doc_id")
    if Path(doc).name != doc:
        raise ValueError("Expected a doc_id without directories")
    stem = Path(doc).stem
    folder = _inside(root, stem)
    pages = sorted(
        (int(m[1]), p.name)
        for p in folder.iterdir()
        if (m := re.fullmatch(r"p(\d+)\.(?:png|jpe?g)", p.name, re.I))
    )
    if not pages or any(i != n for i, (n, _) in enumerate(pages, 1)):
        raise ValueError("Expected consecutive page files starting with p001")
    evidence = array(row.get("evidence_pages"), "evidence_pages")
    if any(type(n) is not int or not 1 <= n <= len(pages) for n in evidence):
        raise ValueError("Missing or invalid one-based evidence_pages")
    return (
        [f"{stem}/{name}" for _, name in pages],
        [f"Page {n}" for n, _ in pages],
        [n - 1 for n in evidence],
    )


def _page_list(row: Row) -> tuple[list[str], list[str], list[int]]:
    names = array(row.get("page_list"), "page_list")
    doc = _field(row, "doc_name")
    if row.get("ans_page_list") in (None, [], "[]"):
        return names, [], []
    evidence = array(row.get("ans_page_list"), "ans_page_list")
    if any(type(n) is not int or n < 0 for n in evidence):
        raise ValueError("Expected zero-based integers in ans_page_list")
    labels, found = [], {}
    for i, name in enumerate(names):
        if not isinstance(name, str):
            raise ValueError("Expected page_list filenames")
        path = Path(name)
        # Distractors can have the same page number; match the document too.
        slide = re.search(r"-(\d+)-\d+$", path.stem)
        match = slide or re.search(r"_page(\d+)$", path.stem)
        if not match or not path.parent.name:
            raise ValueError(
                "Expected <document>/*_pageN or <deck>/*-N-width filenames"
            )
        number = int(match[1]) - int(bool(slide))
        if number < 0:
            raise ValueError("Slide filenames are one-based")
        labels.append(f"Document {path.parent.name} (page {number + 1})")
        if path.parent.name == doc and number in evidence:
            if number in found:
                raise ValueError("Duplicate evidence page")
            found[number] = i
    positions = list(found.values()) if set(found) == set(evidence) else []
    return names, labels, positions


def page_pool(dataset: str, records: Iterable[Row], seed: int) -> Iterator[Row]:
    """Select once per source, before expanding identical inputs across lengths."""
    if dataset == "govreport":
        pool = [
            r for r in records if len(array(r.get("image_list"), "image_list")) >= 50
        ]
        pool.sort(key=lambda r: str(r.get("id", "")))
        yield from random.Random(seed).sample(pool, min(60, len(pool)))
        return
    groups = {}
    for row in records:
        _, _, positions = _page_list(row)
        if positions:
            groups.setdefault(row["doc_name"], []).append(row)
    docs = sorted(groups)
    rng = random.Random(seed + DOC_QA.index(dataset))
    rng.shuffle(docs)
    for doc in docs[: 60 if dataset == "mmlongbench-doc" else 20]:
        yield rng.choice(groups[doc])


def _aliases(row: Row) -> Row:
    if "answers" in row:
        return {"answers": array(row["answers"], "answers")}
    return {"answer": row.get("answer")}


def mp_doc(key: str, row: Row, root: Path, references: bool) -> tuple[Row, Row]:
    ids = array(row.get("page_ids"), "page_ids")
    if "image_1" in row:
        media = [row.get(f"image_{i}") for i in range(1, len(ids) + 1)]
    elif "images" in row:
        media = array(row["images"], "images")
    else:
        media = [multimodal._plain_text(p, "page id") + ".jpg" for p in ids]
    if len(ids) != len(media) or not 1 <= len(ids) <= 20:
        raise ValueError("Expected one image per page_id and at most 20 pages")
    pages = [fit_image(_image(root, m), 1024)[0] for m in media]
    return page_row(key, row, pages, "docvqa"), _aliases(row) if references else {}


def docvqa_cases(
    records: Iterable[Row],
    root: Path,
    lengths: Sequence[int],
    seed: int,
    count: int,
    references: bool,
) -> Iterator[tuple[Row, Row]]:
    # Keep only one fitted image per distinct page, not one copy per question.
    pages, questions = {}, {}
    for i, r in enumerate(records):
        try:
            if "ucsf_document_id" in r or "ucsf_document_page_no" in r:
                doc = r.get("ucsf_document_id")
                page = r.get("ucsf_document_page_no")
                if any(
                    type(v) not in (str, int) or not str(v).strip() for v in (doc, page)
                ):
                    raise ValueError("Expected a document ID and page number")
                identity = (str(doc), str(page))
            else:
                identity = (_field(r, "image"), "")
            if identity not in pages:
                pages[identity] = fit_image(_image(root, r.get("image")), 1024)
                questions[identity] = []
            questions[identity].append(
                {
                    "question": _field(r, "question"),
                    **(_aliases(r) if references else {}),
                }
            )
        except ValueError as exc:
            raise ValueError(f"DocVQA record {i + 1}: {exc}") from exc
    for k in lengths:
        for j in range(count):
            rng = random.Random(f"docvqa:{seed}:{k}:{j}")
            order = sorted(pages)
            rng.shuffle(order)
            room = k * 1024 - 1500
            chosen = []
            for identity in order:
                room -= pages[identity][1] + 8
                if room < 0:
                    break
                chosen.append(identity)
            if len(chosen) < 2:
                raise ValueError("DocVQA mixing requires at least two distinct pages")
            query = rng.choice(questions[rng.choice(chosen)])
            yield page_row(
                f"docvqa-{seed}-{j}@{k}k",
                query,
                [pages[p][0] for p in chosen],
                "docvqa",
            ), query


def video_id(dataset: str, row: Row) -> str:
    if dataset == "vdc":
        name = _field(row, "video_name")
        if name != Path(name).name:
            raise ValueError("Expected video_name without directories")
        return Path(name).stem
    return _field(row, "key" if dataset == "lvbench" else "videoID")


def _frames(row: Row, root: Path, video: str) -> list[Path]:
    if "frames" in row:
        files = [_file(root, p) for p in array(row["frames"], "frames")]
    else:
        # A pre-extracted sequence, not a video container. Numeric rather than
        # lexicographic order also handles unpadded frame numbers.
        folder = _inside(root, video)
        numbered = []
        for p in folder.iterdir():
            if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                match = re.fullmatch(r"(?:f|frame[_-]?)?(\d+)", p.stem)
                if not match:
                    raise ValueError(f"Expected numbered frames in {folder}")
                numbered.append((int(match[1]), _file(root, f"{video}/{p.name}")))
        numbered.sort()
        if any(b[0] != a[0] + 1 for a, b in zip(numbered, numbered[1:])):
            raise ValueError("Frame numbers must be consecutive and distinct")
        files = [p for _, p in numbered]
    if len(set(files)) != len(files):
        raise ValueError("Repeated frame file")
    return files


_TIME = r"(\d+):([0-5]\d):([0-5]\d)[,.](\d{3})"


def _seconds(parts: Sequence[str]) -> float:
    h, m, s, ms = map(int, parts)
    return h * 3600 + m * 60 + s + ms / 1000


def _subtitles(path: Path, times: list[float]) -> str:
    """Include each cue active at a sampled instant once, including overlaps."""
    active = []
    for i, block in enumerate(
        re.split(r"\n[ \t]*\n+", path.read_text(encoding="utf-8-sig").strip())
    ):
        lines = block.strip().splitlines()
        if lines and lines[0].strip().isdigit():
            lines.pop(0)
        match = lines and re.fullmatch(
            rf"{_TIME}\s*-->\s*{_TIME}(?:\s+.*)?", lines[0].strip()
        )
        if not match or len(lines) < 2:
            raise ValueError(f"Invalid SRT cue {i + 1}")
        start, end = _seconds(match.groups()[:4]), _seconds(match.groups()[4:])
        if end < start:
            raise ValueError("SRT cue ends before it starts")
        index = bisect_left(times, start)
        if index < len(times) and times[index] <= end:
            text = re.sub(
                r"</?(?:i|b|u|font)(?:\s+[^>]*)?>", "", " ".join(lines[1:]), flags=re.I
            )
            active.append((index, i, text.strip()))
    return multimodal._plain_text(
        "\n".join(t for _, _, t in sorted(active)), "sampled subtitles"
    )


def _positive(value: Any, name: str) -> float:
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Expected a positive {name}")
    return value


def video_cases(
    dataset: str,
    key: str,
    row: Row,
    root: Path,
    count: int,
    order: str | None,
    metadata: Row,
) -> Iterator[tuple[Row, Row]]:
    video = video_id(dataset, row)
    frames = _frames(row, root, video)
    n = len(frames)
    if n < count:
        raise ValueError(f"Requested {count} frames but found only {n}")
    indices = [(2 * i + 1) * n // (2 * count) for i in range(count)]
    caption = dataset in ("vdc", "video-mme-subtitles")
    if dataset == "video-mme-subtitles":
        meta = metadata.get(video, {})
        if not isinstance(meta, dict) or meta.get("frames", n) != n:
            raise ValueError("Frame count disagrees with video metadata")
        if "fps" in row:
            times = [i / _positive(row["fps"], "frame rate") for i in indices]
        else:
            duration = _positive(
                row.get("duration_s", meta.get("duration")), "duration_s"
            )
            times = [i * duration / n for i in indices]
        subs = _subtitles(
            _file(root, row.get("subtitle", f"subtitle/{video}.srt")), times
        )
        query = "Summarize the events and speakers in chronological order. Quote key lines of dialogue verbatim."
    elif dataset == "vdc":
        query = "Describe the scene, camera movement, people and actions in detail, in chronological order."
    else:
        query = _field(row, "question")
        if dataset == "video-mme":
            query += "\n" + _choices(row.get("options"), labeled=True)
        query += "\nChoose the best option by letter and explain what in the frames supports it."
    # This client has no native video transport or temporal patch merging.
    cap = 210 if count <= 128 else 104
    images = [fit_image(frames[i].read_bytes(), cap)[0] for i in indices]
    result = multimodal.benchmark_row(f"{key}@{count}f", query, images)
    result["max_new"] = 2048 if caption else 1024
    if dataset != "video-mme-subtitles":
        yield result, {}
        return
    markers = multimodal._IMAGE * count
    transcript = f"\nSubtitles:\n{subs}\n\n"
    for position in ("after", "before") if order == "both" else (order,):
        content = (
            markers + transcript if position == "after" else transcript + markers + "\n"
        )
        yield {
            **result,
            "id": f"{result['id']}-{position}",
            "text": result["text"].replace(markers, content, 1),
        }, {}
