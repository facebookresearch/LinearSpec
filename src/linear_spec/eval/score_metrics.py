# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Local answer keys and deterministic per-completion task policies."""

from __future__ import annotations

import math
import re
import unicodedata

from ..data._io import Row

METRICS = {
    "short-gsm8k": "boxed_numeric_accuracy",
    "short-gsm8k-boxed": "boxed_numeric_accuracy",
    "long-mcq": "letter_accuracy",
    "long-mcq-thinking": "letter_accuracy",
    "long-qa": "normalized_exact_proxy",
    "long-qa-thinking": "normalized_exact_proxy",
    "long-uuid": "uuid_recall",
    "long-tracking": "variable_recall",
    "long-code": "first_line_accuracy",
    "retrieval": "exact_tag_proxy",
    "pages-docvqa": "best_span_anls",
    "pages-qa": "relaxed_document_match",
    "pages-summary": "rouge_l_f1",
}

_NUMBER = re.compile(r"-?[0-9]+(?:\.[0-9]+)?")
_UUID = re.compile(r"[\da-f]{8}-(?:[\da-f]{4}-){3}[\da-f]{12}", re.I | re.ASCII)
_TAG = re.compile(r"[0-9a-f]{32}")
_VARIABLE = re.compile(r"\b[A-Z]{5}\b")
_EDGE = re.compile(r"^[^\w$]+|[^\w%]+$")


def _string(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty answer string")
    return value.strip()


def _strings(value: object) -> list[str]:
    if not isinstance(value, list) or not value:
        raise ValueError("Expected a nonempty list of answer strings")
    return [_string(item) for item in value]


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = re.sub(r"[^\w.%\s-]|(?<!\d)\.|\.(?!\d)", " ", text)
    return " ".join(text.split())


def _span_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", re.sub("[™®©]", "", text))
    text = text.translate(str.maketrans("‘’“”–—", "''\"\"--", "*_`"))
    return " ".join(text.lower().split())


def _first_line(text: str) -> str:
    lines = (line.strip() for line in text.splitlines() if line.strip())
    first = next(lines, "")
    return next(lines, "") if first.startswith("```") else first


def _lookup_key(task: str, answers: object) -> Row:
    if not isinstance(answers, dict) or not answers:
        raise ValueError("Expected a nonempty answers object")
    keys = {}
    for name, value in answers.items():
        if task == "long-uuid":
            value = _string(value)
            if not re.fullmatch(r"Station-[0-9]{3}", name) or not _UUID.fullmatch(
                value
            ):
                raise ValueError("Expected a station name and UUID")
        else:
            variables = _strings(value)
            if (
                not re.fullmatch(r"[0-9]{5}", name)
                or not all(_VARIABLE.fullmatch(v) for v in variables)
                or len(set(variables)) != len(variables)
            ):
                raise ValueError(
                    "Expected a five-digit value and distinct five-letter variables"
                )
            value = variables
        keys[name] = value
    return {"answers": keys}


def _document_number(key: str, fmt: str) -> float | None:
    if fmt == "List":
        match = _NUMBER.fullmatch(key)
        if not match:
            return None
    elif fmt in ("Integer", "Float"):
        match = _NUMBER.search(key)
        if not match:
            raise ValueError("Expected a numeric document answer")
    else:
        return None
    value = float(match[0])
    if not math.isfinite(value) or (fmt == "Integer" and not value.is_integer()):
        raise ValueError("Invalid numeric document answer")
    return value


def answer_key(task: str, row: Row) -> Row:
    """Validate and retain only the fields needed to grade this task."""
    if not isinstance(task, str) or task not in METRICS:
        raise ValueError("Unknown scoring task")
    if "answer" in row and "answers" in row:
        raise ValueError("Use answer or answers, not both")
    if task in ("long-uuid", "long-tracking"):
        return _lookup_key(task, row.get("answers"))
    if task in ("long-qa", "long-qa-thinking", "pages-docvqa"):
        aliases = _strings(row.get("answers", [row.get("answer")]))
        normalize = _span_text if task == "pages-docvqa" else _normalize
        if not all(normalize(s) for s in aliases):
            raise ValueError("Empty normalized answer")
        return {"answers": aliases}
    if task == "pages-qa":
        fmt = row.get("answer_format", "String")
        if fmt not in ("String", "Integer", "Float", "List", "None"):
            raise ValueError("Unknown document answer_format")
        items = (
            _strings(row.get("answer"))
            if fmt == "List"
            else [_string(row.get("answer"))]
        )
        for item in items:
            key = _normalize(item)
            if not key:
                raise ValueError("Empty normalized answer")
            _document_number(key, fmt)
        if fmt == "None" and _normalize(items[0]) != "not answerable":
            raise ValueError("Expected 'not answerable' for answer_format None")
        return {"answer_format": fmt, "answer": items if fmt == "List" else items[0]}

    value = _string(row.get("answer"))
    if task.startswith("short-gsm8k"):
        value = value.rsplit("####", 1)[-1].strip()
        if not re.fullmatch(
            r"-?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?", value
        ):
            raise ValueError(
                "Expected a number or a GSM8K solution ending in #### number"
            )
        value = value.replace(",", "")
        if not math.isfinite(float(value)):
            raise ValueError("Expected a finite GSM8K answer")
    elif task.startswith("long-mcq") and not re.fullmatch("[A-D]", value):
        raise ValueError("Expected an answer letter A-D")
    elif task == "retrieval" and not _TAG.fullmatch(value):
        raise ValueError("Expected a 32-digit lowercase hex tag")
    elif task == "long-code":
        value = _string(_first_line(value))
    elif task == "pages-summary" and not re.search("[a-z0-9]", value.lower()):
        raise ValueError("Expected a reference summary with alphanumeric tokens")
    return {"answer": value}


def _boxed_number(text: str) -> float | None:
    # Only the last box counts, even if an earlier box was complete.
    _, command, tail = text.rpartition(r"\boxed")
    tail = tail.lstrip()
    if not command or not tail.startswith("{"):
        return None
    depth = 1
    for index, char in enumerate(tail[1:], 1):
        depth += (char == "{") - (char == "}")
        if depth == 0:
            body = re.sub(
                r"\\(?:textbf|text|mathrm|mbox)\{|\\[,!;]|[ }$,]", "", tail[1:index]
            )
            number = _NUMBER.search(body)
            return float(number[0]) if number else None
    return None


def _letter(text: str) -> str | None:
    text = text.replace("*", "").strip()
    labels = re.findall(
        r"(?i:\banswer(?: is)?)(?: ?:)? ?(?:\( ?)?([A-D])(?![a-zA-Z0-9])",
        " ".join(text.split()),
    )
    if labels:
        return labels[-1]
    match = re.fullmatch(r"\(?([A-D])\)?[.)]?", text.split("\n")[-1].strip())
    return match[1] if match else None


def _recall(text: str, keys: Row, *, tracking: bool) -> float | None:
    # Missing names/values contribute zero, not a smaller denominator.
    found = {}
    for line in text.replace("*", "").splitlines():
        label, colon, content = line.partition(":")
        if not colon:
            continue
        if tracking:
            name = label.lstrip("- \t").strip()
            if name in keys:
                found.setdefault(name, set(_VARIABLE.findall(content)))
        else:
            name = re.sub(r"^[\s\d.)-]+", "", label).strip().lower()
            match = _UUID.search(content)
            if match:
                found.setdefault(name, match[0].lower())
    if tracking:
        if not any(found.values()):
            return None
        hits = [
            len(found.get(k, set()).intersection(v)) / len(v) for k, v in keys.items()
        ]
    else:
        if not any(k.lower() in found for k in keys):
            return None
        hits = [found.get(k.lower()) == v.lower() for k, v in keys.items()]
    return sum(hits) / len(keys)


def _distance(a: str, b: str) -> int:
    """Character edit distance with one row of working storage."""
    costs = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        diagonal, costs[0] = costs[0], i
        for j, y in enumerate(b, 1):
            diagonal, costs[j] = costs[j], min(
                costs[j] + 1, costs[j - 1] + 1, diagonal + (x != y)
            )
    return costs[-1]


def _anls(text: str, answers: list[str]) -> float | None:
    words = _span_text(text).split()
    if not words:
        return None
    best = 0.0
    for answer in answers:
        raw = _span_text(answer)
        for gold in {raw, _EDGE.sub("", raw)} - {""}:
            n = len(gold.split())
            shortest = min(len(words), max(1, n - 2))
            for size in range(shortest, min(len(words), n + 2) + 1):
                for start in range(len(words) - size + 1):
                    span = _EDGE.sub("", " ".join(words[start : start + size]))
                    if span == gold:
                        return 1.0
                    length = max(len(gold), len(span))
                    # Length difference alone can rule out a distance below 0.5.
                    if 2 * abs(len(gold) - len(span)) >= length:
                        continue
                    distance = _distance(gold, span)
                    if 2 * distance < length:
                        best = max(best, 1 - distance / length)
    return best


def _document_match(text: str, ref: Row) -> float | None:
    normalized = _normalize(text)
    if not normalized:
        return None
    numbers = [
        float(x) for x in _NUMBER.findall(re.sub(r"(?<=\d),(?=\d{3}\b)", "", text))
    ]
    fmt = ref["answer_format"]
    items = ref["answer"] if fmt == "List" else [ref["answer"]]
    hits = 0
    for item in items:
        key = _normalize(item)
        value = _document_number(key, fmt)
        if value is not None:
            tolerance = 0 if fmt == "Integer" else max(abs(value) * 0.01, 1e-9)
            hits += any(abs(x - value) <= tolerance for x in numbers)
        else:
            hits += f" {key} " in f" {normalized} "
    return hits / len(items)


def _rouge_l(text: str, reference: str) -> float | None:
    gold = re.findall("[a-z0-9]+", reference.lower())
    output = re.findall("[a-z0-9]+", text.lower())
    if not output:
        return None
    # LCS over the entire summary, not a union of sentence-level matches.
    lengths = [0] * (len(gold) + 1)
    for word in output:
        diagonal = 0
        for j, target in enumerate(gold, 1):
            old = lengths[j]
            lengths[j] = diagonal + 1 if target == word else max(lengths[j - 1], old)
            diagonal = old
    return 2 * lengths[-1] / (len(gold) + len(output))


def score_answer(ref: Row, text: str) -> float | None:
    """Return [0, 1] or None for an unparseable completion (scored as zero)."""
    task = ref["task"]
    thinking = task.startswith("short-") or task.endswith("-thinking")
    _, closed, text = text.rpartition("</think>")
    if (thinking and not closed) or "<think>" in text:
        return None
    text = re.sub(r"<\|[^|>]*\|>", "", text).strip()
    if not text:
        return None
    if task.startswith("short-gsm8k"):
        number = _boxed_number(text)
        return (
            None if number is None else float(abs(number - float(ref["answer"])) < 1e-6)
        )
    if task.startswith("long-mcq"):
        letter = _letter(text)
        return None if letter is None else float(letter == ref["answer"])
    if task in ("long-uuid", "long-tracking"):
        return _recall(text, ref["answers"], tracking=task == "long-tracking")
    if task == "retrieval":
        return float(text == ref["answer"]) if _TAG.fullmatch(text) else None
    if task in ("long-qa", "long-qa-thinking"):
        cleaned = text.replace("*", "")
        parts = re.split(r"(?i)\b(?:final )?answer\s*(?:is\b\s*:?|:)", cleaned)
        answer = (
            parts[-1].strip().partition("\n")[0]
            if len(parts) > 1
            else cleaned.split("\n")[-1]
        )
        value = _normalize(answer)
        return (
            float(any(value == _normalize(s) for s in ref["answers"]))
            if value
            else None
        )
    if task == "long-code":
        line = _first_line(text)
        return float(line == ref["answer"]) if line else None
    if task == "pages-docvqa":
        return _anls(text, ref["answers"])
    if task == "pages-qa":
        return _document_match(text, ref)
    if task == "pages-summary":
        return _rouge_l(text, ref["answer"])
    raise ValueError("Unknown scoring task")
