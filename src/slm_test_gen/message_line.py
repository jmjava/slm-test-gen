"""Append one chat training row as a JSON line."""

from __future__ import annotations

import json
from pathlib import Path

from slm_test_gen.message_row import message_row


def write_message_line(path: Path, instruction: str, answer: str) -> None:
    """Append one message_row JSON object as a single line.

    path must be a pathlib.Path. A name that is usage-train.jsonl, or that
    case-folds to that name, raises ValueError before the file is opened.
    A path part containing a newline, carriage return, or NUL raises
    ValueError before the file is opened. A symbolic link raises ValueError
    before it is opened. A path that is not a Path raises ValueError.
    The appended object is the result of message_row(instruction, answer).
    """
    if not isinstance(path, Path):
        raise ValueError("path must be a pathlib.Path")
    if path.name.casefold() == "usage-train.jsonl":
        raise ValueError("path name must not be usage-train.jsonl")
    for part in path.parts:
        if "\n" in part or "\r" in part or "\0" in part:
            raise ValueError(
                "path part must not contain a newline, carriage return, or NUL"
            )
    if path.is_symlink():
        raise ValueError("path must not be a symlink")
    row = message_row(instruction, answer)
    line = json.dumps(row, ensure_ascii=False)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line + "\n")
