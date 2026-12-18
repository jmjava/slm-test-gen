"""Keep a pinned caller only when the fetched bytes match the pinned bytes."""

from __future__ import annotations


def same_bytes(pinned: object, fetched: object) -> bytes:
    """Return ``pinned`` when both values are bytes and they compare equal.

    A value that is not bytes, including str and bytearray, raises ValueError
    before the values are compared. Unequal bytes raise ValueError. The error
    does not include the byte values.
    """
    if not isinstance(pinned, bytes) or not isinstance(fetched, bytes):
        raise ValueError("pinned and fetched values must be bytes")
    if pinned != fetched:
        raise ValueError("pinned bytes do not match fetched bytes")
    return pinned
