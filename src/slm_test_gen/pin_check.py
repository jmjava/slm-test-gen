"""Return a pinned commit sha only when the bytes match the record."""

from __future__ import annotations

from slm_test_gen.pin_digest import digest_matches


def check_pin(record: object, data: object) -> object:
    """Return ``record["sha"]`` when ``data`` matches the pinned size and digest.

    ``record`` must be a dict and ``data`` must be bytes. ``record["size"]``
    must be an int, not a bool, and equal to ``len(data)``. A size that does
    not equal the byte length raises ValueError before the digest is checked.
    The error does not include the data. ``digest_matches`` must accept
    ``record["digest"]``.
    """
    if not isinstance(record, dict):
        raise ValueError("record must be a dict")
    if not isinstance(data, bytes):
        raise ValueError("data must be bytes")
    size = record["size"]
    if isinstance(size, bool) or not isinstance(size, int):
        raise ValueError("size must be an int")
    if size != len(data):
        raise ValueError("size does not match byte length")
    digest_matches(data, record["digest"])
    return record["sha"]
