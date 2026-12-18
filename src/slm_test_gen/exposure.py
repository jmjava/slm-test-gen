"""10-gram overlap between exam files and a base-model pretraining corpus.

One shared 10-gram is recorded. It does not reject a task. A missing corpus
is not zero overlap: the function returns an empty list, and the manifest
keeps the string not_configured. Files larger than 1_000_000 bytes are
skipped when the text is read. The published exam directory is not walked.
A measurement records corpus_root and corpus_sha256 from sorted relative
paths and sizes, without hashing file contents.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from slm_test_gen.clones import shared_ngrams

PUBLISHED_EXAM = "/run/media/ubuntu/Shared/github/qwen3-coder-paper/exam"
_MAX_BYTES = 1_000_000
_SKIP_DIRS = {".git", "graphify-out", "__pycache__", ".venv", "node_modules", "holdout", "admissions"}


def pretraining_overlap(exam_texts: list[tuple[str, str]], corpus_root: Path | None) -> list[dict]:
    """Exam name and corpus file for each shared 10-gram.

    ``corpus_root`` None, a missing directory, or the published exam returns
    an empty list. That empty list is not a measurement.
    """
    if corpus_root is None or not isinstance(corpus_root, Path) or not corpus_root.is_dir() or _inside_published_exam(corpus_root):
        return []
    pending = [(str(name), text) for name, text in exam_texts if text and text.strip()]
    if not pending:
        return []
    found: list[dict] = []
    for path in _files(Path(os.path.realpath(corpus_root)), size_cap=_MAX_BYTES):
        try:
            body = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if not body.strip():
            continue
        relative = path.relative_to(Path(os.path.realpath(corpus_root))).as_posix()
        for name, text in pending:
            if shared_ngrams(text, body):
                found.append({"exam": name, "corpus_file": relative})
    found.sort(key=lambda item: (item["exam"], item["corpus_file"]))
    return found


def manifest_pretraining_overlap(
    exam_files: list[str],
    sources: Path | None,
    corpus: Path | None,
) -> dict | str:
    """Manifest value for exam files against ``corpus``.

    None, a missing path, and the published exam stay ``not_configured``.
    A real corpus directory is the pair list plus ``corpus_root`` and
    ``corpus_sha256``.
    """
    if corpus is None or not isinstance(corpus, Path) or not corpus.is_dir() or _inside_published_exam(corpus):
        return "not_configured"
    if sources is not None and _inside_published_exam(sources):
        return "not_configured"
    real = Path(os.path.realpath(corpus))
    return {
        "corpus_root": str(real),
        "corpus_sha256": corpus_sha256(real),
        "pairs": pretraining_overlap(_exam_bodies(exam_files, sources), real),
    }


def corpus_sha256(root: Path) -> str:
    """sha256 of sorted relative paths and sizes. File contents are not read."""
    if _inside_published_exam(root):
        raise ValueError("corpus is the published exam")
    digest = hashlib.sha256()
    real = Path(os.path.realpath(root))
    for path in _files(real, size_cap=None):
        relative = path.relative_to(real).as_posix()
        size = path.stat().st_size
        digest.update(f"{relative}\t{size}\n".encode("utf-8"))
    return digest.hexdigest()


def _exam_bodies(exam_files: list[str], sources: Path | None) -> list[tuple[str, str]]:
    if sources is None or not isinstance(sources, Path) or not sources.is_dir() or _inside_published_exam(sources):
        return []
    root = Path(os.path.realpath(sources))
    bodies: list[tuple[str, str]] = []
    for name in exam_files:
        relative = str(name).replace("\\", "/")
        path = sources / relative
        try:
            Path(os.path.realpath(path)).relative_to(root)
        except (OSError, ValueError):
            continue
        text = _read_capped(path)
        if text:
            bodies.append((relative, text))
    return bodies


def _files(root: Path, *, size_cap: int | None) -> list[Path]:
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(dirpath)
        if _inside_published_exam(current):
            dirnames.clear()
            continue
        kept: list[str] = []
        for name in sorted(dirnames):
            child = current / name
            if name in _SKIP_DIRS or _inside_published_exam(child):
                continue
            kept.append(name)
        dirnames[:] = kept
        for name in sorted(filenames):
            path = current / name
            if _readable(path, size_cap=size_cap):
                found.append(path)
    found.sort(key=lambda item: item.relative_to(root).as_posix())
    return found


def _read_capped(path: Path) -> str:
    if not _readable(path, size_cap=_MAX_BYTES):
        return ""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _readable(path: Path, *, size_cap: int | None) -> bool:
    if _inside_published_exam(path):
        return False
    try:
        if path.is_symlink() or not path.is_file():
            return False
        if size_cap is not None and path.stat().st_size > size_cap:
            return False
        return True
    except OSError:
        return False


def _inside_published_exam(path: Path) -> bool:
    try:
        candidate = os.path.realpath(os.path.expanduser(os.fspath(path)))
    except (OSError, ValueError):
        return True
    exam = os.path.realpath(os.path.expanduser(PUBLISHED_EXAM))
    try:
        return os.path.commonpath([candidate, exam]) == exam
    except ValueError:
        return False
