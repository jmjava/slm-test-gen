"""Keep a training candidate directory inside its output root."""

from __future__ import annotations

from pathlib import Path

_CONTROLS = frozenset("\n\r\x00")


def candidate_dir(root: Path, name: str) -> Path:
    """Return ``root / name`` when ``name`` is a single path segment.

    ``name`` must be a non-empty string. A non-string name, a blank name,
    or a name that contains a newline, a carriage return, a NUL, a slash,
    a backslash, or a ``.`` or ``..`` segment raises ValueError before the
    path is joined. ``root`` must be a ``pathlib.Path``. The returned path's
    parent is ``root``.
    """
    if not isinstance(name, str):
        raise ValueError("name must be a string")
    if any(character in _CONTROLS for character in name):
        raise ValueError("name must not contain a newline, carriage return, or NUL")
    if "/" in name or "\\" in name:
        raise ValueError("name must be a single path segment")
    if name.strip() == "":
        raise ValueError("name must not be blank")
    if name in {".", ".."}:
        raise ValueError("name must not be a . or .. segment")
    if not isinstance(root, Path):
        raise ValueError("root must be a pathlib.Path")
    candidate = root / name
    if candidate.parent != root:
        raise ValueError("candidate directory must stay inside the output root")
    return candidate
