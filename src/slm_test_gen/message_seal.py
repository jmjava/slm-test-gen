"""Seal a messages file with the SHA-256 of its bytes."""

from __future__ import annotations

import hashlib
from pathlib import Path


def seal_messages(path: Path) -> str:
    """Return the lowercase hex SHA-256 of the file bytes.

    path must be a pathlib.Path. A path whose name case-folds to
    usage-train.jsonl raises ValueError before the file is opened. A path
    that is a symlink raises ValueError before the bytes are read. A path
    that is not a regular file raises ValueError.
    """
    if not isinstance(path, Path):
        raise ValueError("path must be a pathlib.Path")
    if path.name.casefold() == "usage-train.jsonl":
        raise ValueError("path name must not be usage-train.jsonl")
    if path.is_symlink():
        raise ValueError("path must not be a symlink")
    if not path.is_file():
        raise ValueError("path must be a regular file")
    return hashlib.sha256(path.read_bytes()).hexdigest()
