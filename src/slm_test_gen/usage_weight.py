"""Weight each row by how many rows share its repository."""

from __future__ import annotations


def weight_rows(rows: list[dict]) -> list[dict]:
    """Return a new list of row copies with an inverse-frequency weight.

    The weight is 1 divided by the number of rows that share that repo.
    Order matches the input. The input list and its row dicts are not
    mutated. A row that is not a dict, or whose repo is not a non-empty
    string, raises ValueError and names that row's index. An empty list
    returns an empty list.
    """
    counts: dict[str, int] = {}
    repos: list[str] = []
    for index, row in enumerate(rows):
        repo = _repo(index, row)
        repos.append(repo)
        counts[repo] = counts.get(repo, 0) + 1

    weighted: list[dict] = []
    for row, repo in zip(rows, repos, strict=True):
        copied = dict(row)
        copied["weight"] = 1 / counts[repo]
        weighted.append(copied)
    return weighted


def _repo(index: int, row: object) -> str:
    if not isinstance(row, dict):
        raise ValueError(f"row {index} is not a dict")
    repo = row.get("repo")
    if not isinstance(repo, str) or repo == "":
        raise ValueError(f"row {index} repo must be a non-empty string")
    return repo
