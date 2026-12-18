"""Scan a caller before it is saved.

``screen_caller`` calls ``scan_secrets`` on the source it is given. It does
not open files or write files, and a rejection names only the marker kind.
"""

from __future__ import annotations

from slm_test_gen.secret_scan import scan_secrets


def screen_caller(source: str) -> str:
    """Return ``source`` when ``scan_secrets`` returns an empty list.

    A private-key line raises ``ValueError`` whose message is only the
    marker kind. A caller that only constructs a client is returned
    unchanged. Nothing is written to a file.
    """
    markers = scan_secrets(source)
    if markers:
        raise ValueError(markers[0])
    return source
