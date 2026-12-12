"""Near-duplicate checks over prompt-like text."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

SKIP_DIRS = {".git", "graphify-out", "__pycache__", ".venv", "node_modules", "holdout", "admissions"}
TEXT_FIELDS = ("instruction", "prompt", "text", "input", "response", "output", "content")


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", text.lower()))


def jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def near_duplicate(left: str, right: str, threshold: float) -> bool:
    """True when two texts are the same question.

    A short shared stem does not count. Containment requires 80 characters.
    Jaccard runs only when the lengths are close, so a long answer that
    mentions a short prompt is not treated as the same item.
    """
    a = normalize(left)
    b = normalize(right)
    if not a or not b:
        return False
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    if len(shorter) >= 80 and shorter in longer:
        return True
    if len(shorter) / len(longer) < 0.8:
        return False
    return jaccard(tokens(a), tokens(b)) >= threshold


def duplicate_hits(text: str, documents: list[Document], threshold: float) -> list[str]:
    hits: list[str] = []
    for document in documents:
        if near_duplicate(text, document.text, threshold):
            hits.append(document.doc_id)
    return hits


def load_corpus(path: Path) -> list[Document]:
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    files = [path] if path.is_file() else _files(path)
    documents: list[Document] = []
    for file in files:
        documents.extend(_read_file(file))
    return documents


def _files(root: Path) -> list[Path]:
    found: list[Path] = []
    if not root.is_dir():
        return found
    for file in sorted(root.rglob("*")):
        if not file.is_file():
            continue
        nested = file.relative_to(root).parts[:-1]
        if any(part in SKIP_DIRS for part in nested):
            continue
        found.append(file)
    return found


def _read_file(file: Path) -> list[Document]:
    suffix = file.suffix.lower()
    if suffix == ".jsonl":
        return _jsonl(file)
    if suffix == ".json":
        return _json(file)
    if suffix in {".txt", ".md"}:
        text = file.read_text(encoding="utf-8", errors="replace").strip()
        return [Document(str(file), text)] if text else []
    return []


def _jsonl(file: Path) -> list[Document]:
    documents: list[Document] = []
    for index, line in enumerate(file.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        documents.extend(_from_object(payload, f"{file}#{index}"))
    return documents


def _json(file: Path) -> list[Document]:
    try:
        payload = json.loads(file.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    if isinstance(payload, list):
        documents: list[Document] = []
        for index, item in enumerate(payload, start=1):
            documents.extend(_from_object(item, f"{file}#{index}"))
        return documents
    if isinstance(payload, dict):
        for key in ("examples", "data", "items"):
            if isinstance(payload.get(key), list):
                documents = []
                for index, item in enumerate(payload[key], start=1):
                    documents.extend(_from_object(item, f"{file}#{index}"))
                return documents
        return _from_object(payload, str(file))
    return []


def _from_object(payload: object, doc_id: str) -> list[Document]:
    if isinstance(payload, str):
        text = payload.strip()
        return [Document(doc_id, text)] if text else []
    if not isinstance(payload, dict):
        return []
    documents: list[Document] = []
    for field in TEXT_FIELDS:
        value = payload.get(field)
        if isinstance(value, str) and value.strip():
            documents.append(Document(f"{doc_id}:{field}", value))
    return documents
