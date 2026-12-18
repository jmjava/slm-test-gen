"""Record a pinned file by commit sha, size, and content digest."""

from __future__ import annotations

from slm_test_gen.source_pin import require_pin

_HEX = frozenset("0123456789abcdef")
_DIGEST_LENGTH = 64


def pinned_file(sha: object, size: object, digest: object) -> dict[str, object]:
    """Return ``sha``, ``size``, and ``digest`` when each field is valid.

    ``sha`` must pass ``require_pin``, so it is 40 lowercase hex characters.
    ``size`` must be an int, not a bool, and at least 0. ``digest`` must be
    exactly 64 lowercase hex characters. A bool size, a negative size, a
    non-string digest, an uppercase digest, or a short digest raises ValueError.
    """
    checked = require_pin(sha)
    if isinstance(size, bool) or not isinstance(size, int):
        raise ValueError("size must be an int")
    if size < 0:
        raise ValueError("size must be at least 0")
    if not isinstance(digest, str):
        raise ValueError("digest must be a string")
    if any(character.isupper() for character in digest):
        raise ValueError("digest must be lowercase hex")
    if len(digest) != _DIGEST_LENGTH or any(character not in _HEX for character in digest):
        raise ValueError("digest must be exactly 64 lowercase hex characters")
    return {"sha": checked, "size": size, "digest": digest}
