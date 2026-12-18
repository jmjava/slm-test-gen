"""Reject a search hit before download.

A fork, a non-empty mirror URL, or an excluded owner/name is refused.
The name is returned unchanged when the hit may be downloaded.
"""

from __future__ import annotations

EXCLUDED_REPOS = frozenset({
    "jmjava/embabel-slm",
    "jmjava/embabel-v1-learning",
    "jmjava/drivine-slm",
})


def reject_search_hit(name: str, fork: bool, mirror_url: str | None) -> str:
    """Return the owner/name when the hit is not a fork, a mirror, or excluded.

    A non-string name, a true fork flag, a non-empty mirror URL, or an
    excluded name raises ValueError. None and an empty string are empty
    mirrors. The name is not rewritten.
    """
    if not isinstance(name, str):
        raise ValueError("repository name must be a string")
    if fork:
        raise ValueError("repository is a fork")
    if mirror_url:
        raise ValueError("repository has a mirror URL")
    if name in EXCLUDED_REPOS:
        raise ValueError("repository is excluded")
    return name
