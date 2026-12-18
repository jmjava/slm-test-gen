"""Append one search-query record per call as a JSON line."""

from __future__ import annotations

import json
from os import PathLike


def record_query(path: str | PathLike[str], query: str, page: int, at: str) -> None:
    """Append ``{"query", "page", "at"}`` to ``path``.

    ``query`` is a non-empty string with no newline, carriage return, or NUL.
    ``page`` is an int of at least 1, and not a bool. ``at`` is a non-empty
    string. A bad field raises ``ValueError`` before the file is opened.
    """
    if not isinstance(query, str) or query == "" or "\n" in query or "\r" in query or "\0" in query:
        raise ValueError("query must be a non-empty string with no newline, carriage return, or NUL")
    if isinstance(page, bool) or not isinstance(page, int) or page < 1:
        raise ValueError("page must be an int >= 1")
    if not isinstance(at, str) or at == "":
        raise ValueError("at must be a non-empty string")

    line = json.dumps({"query": query, "page": page, "at": at}, ensure_ascii=False)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(line + "\n")
