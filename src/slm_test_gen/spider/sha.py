"""A search hit is kept only when it names the commit that was fetched."""

from __future__ import annotations

_HEX = frozenset("0123456789abcdef")
_LENGTH = 40
_FORBIDDEN = frozenset("\n\r\x00")


def hit_sha(hit: object) -> str:
    """Return ``hit["sha"]`` when it is exactly 40 lowercase hex characters.

    A hit that is not a dict raises ValueError. A missing sha, a non-string
    sha, a short sha, an uppercase sha, or a sha that contains a newline, a
    carriage return, or a NUL raises ValueError. Nothing is written.
    """
    if not isinstance(hit, dict):
        raise ValueError("hit must be a dict")
    if "sha" not in hit:
        raise ValueError("sha is missing")
    sha = hit["sha"]
    if not isinstance(sha, str):
        raise ValueError("sha must be a string")
    if any(character in _FORBIDDEN for character in sha):
        raise ValueError("sha must not contain a newline, carriage return, or NUL")
    if any(character.isupper() for character in sha):
        raise ValueError("sha must be lowercase hex")
    if len(sha) < _LENGTH:
        raise ValueError("sha must be 40 lowercase hex characters")
    if len(sha) != _LENGTH or any(character not in _HEX for character in sha):
        raise ValueError("sha must be exactly 40 lowercase hex characters")
    return sha
