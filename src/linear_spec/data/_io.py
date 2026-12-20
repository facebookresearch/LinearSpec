# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Shared local file handling for the data commands."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, TextIO

Row = dict[str, Any]


def local_directory(path: str) -> Path:
    directory = Path(path).resolve()
    if not directory.is_dir():
        raise ValueError(f"Expected a local directory: {path}")
    return directory


def json_rows(
    paths: Iterable[Path], validate: Callable[[Row], None] | None = None
) -> Iterator[Row]:
    for path in paths:
        if not path.is_file():
            raise ValueError(f"Expected a local file: {path}")
        with path.open(encoding="utf-8") as source:
            for number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("Expected a JSON object")
                    if validate is not None:
                        validate(row)
                except ValueError as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc
                yield row


@contextmanager
def fresh_output(path: Path) -> Iterator[Path]:
    """Stage a file or directory so a failed run cannot leave a partial result."""
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Choose a new output path: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as work:
        staged = Path(work) / path.name
        yield staged
        staged.rename(path)


@contextmanager
def json_output(path: Path) -> Iterator[TextIO]:
    with fresh_output(path) as staged, staged.open("w", encoding="utf-8") as stream:
        yield stream


def write_row(stream: TextIO, row: Row) -> None:
    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
