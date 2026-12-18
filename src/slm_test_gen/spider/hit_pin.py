"""Pair a hit sha with its path."""

from __future__ import annotations

from pathlib import PurePosixPath, PureWindowsPath

from slm_test_gen.spider.sha import hit_sha

_CONTROLS = frozenset("\n\r\x00")


def hit_pin(hit: object) -> dict[str, str]:
    """Return ``sha`` and ``path`` for one search hit.

    ``sha`` comes from ``hit_sha``. ``path`` is ``hit["path"]`` and must be a
    non-empty string. A path that is absolute, or that contains a newline, a
    carriage return, a NUL, a backslash, or a ``..`` segment raises ValueError
    before the dict is returned. A missing path raises ValueError. Nothing is
    written.
    """
    sha = hit_sha(hit)
    if not isinstance(hit, dict):
        raise ValueError("hit must be a dict")
    if "path" not in hit:
        raise ValueError("path is missing")
    path = hit["path"]
    if not isinstance(path, str):
        raise ValueError("path must be a string")
    if any(character in _CONTROLS for character in path):
        raise ValueError("path must not contain a newline, carriage return, or NUL")
    if path == "":
        raise ValueError("path must be a non-empty string")
    if "\\" in path:
        raise ValueError("path must not contain a backslash")
    if PurePosixPath(path).is_absolute() or PureWindowsPath(path).is_absolute():
        raise ValueError("path must not be absolute")
    if any(segment == ".." for segment in path.split("/")):
        raise ValueError("path must not contain a .. segment")
    return {"sha": sha, "path": path}
