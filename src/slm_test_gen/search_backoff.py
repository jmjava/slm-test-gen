"""Seconds to wait after a GitHub code search response.

A 403 or 429 waits 2, 4, then 8 seconds. The fourth attempt is refused.
Any other status waits 0 seconds. Status and attempt are ints.
A bool is not an int.
"""

from __future__ import annotations


def backoff_seconds(status: int, attempt: int) -> int:
    """Return the wait in seconds for this status and attempt.

    ``attempt`` starts at 1. Status 403 or 429 returns 2, 4, or 8.
    Attempt 4 or more raises ValueError. Any other status returns 0.
    A non-int status or attempt raises ValueError before a wait is chosen.
    """
    if type(status) is not int or type(attempt) is not int:
        raise ValueError("status and attempt must be ints")
    if attempt < 1 or attempt >= 4:
        raise ValueError("attempt must be 1, 2, or 3")
    if status == 403 or status == 429:
        return 2**attempt
    return 0
