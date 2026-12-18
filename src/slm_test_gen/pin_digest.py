"""Keep a caller only when the bytes match a pinned SHA-256 digest."""

from __future__ import annotations

import hashlib

_LOWER_HEX = frozenset("0123456789abcdef")


def digest_matches(data: object, digest: object) -> str:
    """Return ``digest`` when ``data`` is bytes and its SHA-256 equals ``digest``.

    A value that is not bytes raises ValueError before the hash is computed.
    A digest that is not 64 lowercase hex characters raises ValueError.
    A digest that does not match raises ValueError. The error does not include
    the data or the digest.
    """
    if not isinstance(data, bytes):
        raise ValueError("data must be bytes")
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in _LOWER_HEX for character in digest)
    ):
        raise ValueError("digest must be 64 lowercase hex characters")
    actual = hashlib.sha256(data).hexdigest()
    if actual != digest:
        raise ValueError("digest does not match")
    return digest
