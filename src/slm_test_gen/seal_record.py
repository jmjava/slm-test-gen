"""Build a seal record and write it only when the export is complete.

The published exam directory is a different tree. ``realpath`` refuses that
destination and every file inside it. This module does not read it.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import subprocess
from pathlib import Path

PUBLISHED_EXAM = "/run/media/ubuntu/Shared/github/qwen3-coder-paper/exam"
PUBLISHED = Path(PUBLISHED_EXAM) / "seal.json"
CHECKER = "python -m slm_test_gen.judge"
_CHECKER_FILES = ("clones.py", "judge.py", "oracles.py", "syntax.py")
_GRAMMARS = (
    "tree-sitter",
    "tree-sitter-java",
    "tree-sitter-javascript",
    "tree-sitter-kotlin",
    "tree-sitter-python",
    "tree-sitter-typescript",
)
_HEX = "0123456789abcdefABCDEF"
_REPO = Path(__file__).resolve().parents[2]


def build_record(tool_commit: str, upstream_commits: list, model_digest: str) -> dict:
    """The fields that name an export. The checker is this repository's judge."""
    return {
        "tool_commit": tool_commit,
        "upstream_commits": upstream_commits,
        "model_digest": model_digest,
        "checker": CHECKER,
        "checker_hash": checker_hash(),
        "tool_dirty": tool_dirty(),
    }


def checker_hash() -> str:
    """sha256 of the checker sources plus the installed grammar versions.

    File bytes are taken in sorted filename order. Each installed distribution
    then contributes one ``name==version`` line from ``importlib.metadata``,
    also in sorted name order.
    """
    digest = hashlib.sha256()
    root = Path(__file__).resolve().parent
    for name in sorted(_CHECKER_FILES):
        digest.update((root / name).read_bytes())
    for package in _GRAMMARS:
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError as exc:
            raise ValueError(f"{package} is not installed") from exc
        digest.update(f"{package}=={version}\n".encode("utf-8"))
    return digest.hexdigest()


def tool_dirty() -> bool:
    """True when ``git status --porcelain`` of this repository prints anything."""
    completed = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=_REPO,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise ValueError("git status failed")
    return bool(completed.stdout.strip())


def write_seal(record: dict, destination: Path | str) -> None:
    """Write JSON when the record is a complete new export.

    A destination that resolves to the published exam raises ValueError
    before any file is created. An existing destination raises FileExistsError.
    ``tool_dirty`` True raises ValueError.
    """
    if _inside_published(destination):
        raise ValueError("refusing the published seal")
    _require_record(record)
    payload = (json.dumps(record, indent=2) + "\n").encode("utf-8")
    _write_exclusive(destination, payload)


def _write_exclusive(destination: Path | str, payload: bytes) -> None:
    resolved = Path(os.path.realpath(os.path.expanduser(os.fspath(destination))))
    if _inside_resolved(resolved):
        raise ValueError("refusing the published seal")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    if _inside_resolved(resolved):
        raise ValueError("refusing the published seal")
    directory = os.open(resolved.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fd = os.open(
            resolved.name,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,
            0o644,
            dir_fd=directory,
        )
    finally:
        os.close(directory)
    try:
        view = memoryview(payload)
        while view:
            written = os.write(fd, view)
            if written == 0:
                raise OSError("short write")
            view = view[written:]
    finally:
        os.close(fd)


def _inside_published(destination: Path | str) -> bool:
    try:
        candidate = os.path.realpath(os.path.expanduser(os.fspath(destination)))
    except (OSError, ValueError):
        return True
    return _inside_resolved(Path(candidate))


def _inside_resolved(candidate: Path) -> bool:
    exam = os.path.realpath(os.path.expanduser(PUBLISHED_EXAM))
    try:
        return os.path.commonpath([str(candidate), exam]) == exam
    except ValueError:
        return False


def _require_record(record: dict) -> None:
    if not isinstance(record, dict):
        raise ValueError("record must be a dict")
    if not _hex40(record.get("tool_commit")):
        raise ValueError("tool_commit must be a 40-hex string")
    commits = record.get("upstream_commits")
    if not isinstance(commits, list) or not commits:
        raise ValueError("upstream_commits must be a non-empty list")
    for item in commits:
        if not isinstance(item, dict):
            raise ValueError("upstream_commits entries must be objects")
        path = item.get("path")
        if not isinstance(path, str) or not path.strip():
            raise ValueError("upstream_commits path must be a non-empty string")
        if not _hex40(item.get("commit")):
            raise ValueError("upstream_commits commit must be a 40-hex string")
        if "dirty" in item and item.get("dirty") is not False:
            raise ValueError("upstream_commits dirty must be false")
    digest = record.get("model_digest")
    if not isinstance(digest, str) or not digest.strip():
        raise ValueError("model_digest must be a non-empty string")
    if record.get("checker") != CHECKER:
        raise ValueError("checker must be python -m slm_test_gen.judge")
    if record.get("checker_hash") != checker_hash():
        raise ValueError("checker_hash does not match the installed checker")
    if tool_dirty() or record.get("tool_dirty") is not False:
        raise ValueError("tool_dirty must be false")
    if record.get("behavior_test") != "configured":
        raise ValueError("behavior_test must be configured")
    if not _has_numeric(record.get("untrained_score")):
        raise ValueError("untrained_score must be a dict with a numeric field")


def _hex40(value: object) -> bool:
    return isinstance(value, str) and len(value) == 40 and all(char in _HEX for char in value)


def _has_numeric(value: object) -> bool:
    if not isinstance(value, dict):
        return False
    return any(_number(item) for item in value.values())


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)
