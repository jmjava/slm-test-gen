"""Refuse a premature untrained score.

score_allowed returns None only when the record, exam path, checker, and
MemAvailable all allow a later score. It does not start a process, open a
model, write a file, or read an untrained score.
"""

from __future__ import annotations

import os
import re

PUBLISHED_EXAM = "/run/media/ubuntu/Shared/github/qwen3-coder-paper/exam"
CHECKER = "python -m slm_test_gen.judge"
_HEX = "0123456789abcdefABCDEF"
_MEM_AVAILABLE = re.compile(r"^MemAvailable:\s*(\d+)\s+kB\s*$")


def score_allowed(record, *, meminfo: str, required_kib: int = 56_000_000) -> None:
    """Return None when a score is allowed. Raise ValueError otherwise.

    The published exam is refused by realpath. A path that resolves inside
    that directory is refused. This function does not open that directory.
    """
    if not isinstance(record, dict):
        raise ValueError("record must be a dict")
    if record.get("behavior_test") != "configured":
        raise ValueError("behavior_test must be configured")
    if _inside_published_exam(record.get("exam_dir")):
        raise ValueError("exam_dir is the published exam")
    digest = record.get("model_digest")
    if not isinstance(digest, str) or not digest.strip():
        raise ValueError("model_digest is empty")
    exam_sha = record.get("exam_sha256")
    if not _hex64(exam_sha):
        raise ValueError("exam_sha256 must be a 64-hex string")
    if record.get("checker") != CHECKER:
        raise ValueError("checker must be python -m slm_test_gen.judge")
    if type(required_kib) is not int:
        raise ValueError("required_kib must be an int")
    available = mem_available_kib(meminfo)
    if available < required_kib:
        raise ValueError(f"MemAvailable {available} kB is below {required_kib} kB")
    return None


def mem_available_kib(meminfo: str) -> int:
    """Return MemAvailable in kB. A bool is not accepted as that number."""
    if not isinstance(meminfo, str):
        raise ValueError("meminfo must be text")
    for line in meminfo.splitlines():
        if not line.startswith("MemAvailable:"):
            continue
        match = _MEM_AVAILABLE.fullmatch(line)
        if match is None:
            raise ValueError("MemAvailable is not an int")
        value = int(match.group(1))
        if type(value) is not int:
            raise ValueError("MemAvailable is not an int")
        return value
    raise ValueError("MemAvailable line is missing")


def _hex64(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in _HEX for char in value)


def _inside_published_exam(exam_dir: object) -> bool:
    if not isinstance(exam_dir, str) or not exam_dir.strip():
        raise ValueError("exam_dir must be a path")
    try:
        candidate = os.path.realpath(os.path.expanduser(exam_dir))
    except (OSError, ValueError):
        return True
    exam = os.path.realpath(os.path.expanduser(PUBLISHED_EXAM))
    try:
        return os.path.commonpath([candidate, exam]) == exam
    except ValueError:
        return False
