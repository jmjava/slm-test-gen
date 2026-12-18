"""Keep at most a fixed number of rows from each repository."""

from __future__ import annotations


def cap_rows(rows: list[dict], maximum: int) -> list[dict]:
    """Return rows in their original order, with at most `maximum` per repo.

    `maximum` is checked before any row is kept. It must be an int of at
    least 1. A bool is rejected. A row that is not a dict, or whose repo is
    not a non-empty string, raises ValueError and names that row's index.
    """
    if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 1:
        raise ValueError("maximum must be an int of at least 1")

    kept: list[dict] = []
    seen: dict[str, int] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"row {index} is not a dict")
        repo = row.get("repo")
        if not isinstance(repo, str) or repo == "":
            raise ValueError(f"row {index} repo must be a non-empty string")
        count = seen.get(repo, 0)
        if count >= maximum:
            continue
        seen[repo] = count + 1
        kept.append(row)
    return kept
