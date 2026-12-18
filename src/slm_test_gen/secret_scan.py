"""Reject caller source that contains a secret before it can be saved.

``scan_secrets`` only reads the text it is given. It does not open files,
write files, or include a secret value in an error.
"""

from __future__ import annotations

import re

_AWS_ACCESS_KEY = re.compile(r"(?<![A-Za-z0-9])AKIA[A-Z]{16}")
_ASSIGNMENT = re.compile(r"(?<![A-Za-z0-9_])(password|secret|api_key)(?![A-Za-z0-9_])\s*=")
_PRIVATE_KEY_LINE = "-----BEGIN PRIVATE KEY-----"
_QUOTES = ("'''", '"""', "'", '"', "`")


def scan_secrets(text: str) -> list[str]:
    """Return an empty list when ``text`` has no secret marker.

    A non-string raises ``ValueError`` before any marker is considered.
    A private-key line, an ``AKIA`` key, or a long quoted ``password``,
    ``secret``, or ``api_key`` assignment raises ``ValueError`` whose
    message is only that marker kind.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    earliest = _earliest_marker(text)
    if earliest is not None:
        raise ValueError(earliest)
    return []


def _earliest_marker(text: str) -> str | None:
    found: list[tuple[int, str]] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        if line.strip() == _PRIVATE_KEY_LINE:
            found.append((offset, "private_key"))
        offset += len(line)
    for match in _AWS_ACCESS_KEY.finditer(text):
        found.append((match.start(), "aws_access_key"))
    for match in _ASSIGNMENT.finditer(text):
        value = _quoted_value(text, match.end())
        if value is not None and len(value) >= 12:
            found.append((match.start(), match.group(1)))
    if not found:
        return None
    found.sort(key=lambda item: item[0])
    return found[0][1]


def _quoted_value(text: str, start: int) -> str | None:
    index = start
    while index < len(text) and text[index] in " \t\r\n":
        index += 1
    if index >= len(text):
        return None
    for quote in _QUOTES:
        if text.startswith(quote, index):
            end = text.find(quote, index + len(quote))
            if end == -1:
                return None
            return text[index + len(quote) : end]
    return None
