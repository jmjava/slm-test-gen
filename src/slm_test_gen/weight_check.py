"""Return a row weight only when a trainer could multiply by it.

require_weight does not scale a row. The value must be an int or a float,
not a bool, finite, greater than 0, and at most 1. Invalid weights raise
ValueError before any row is scaled.
"""

from __future__ import annotations

import math


def require_weight(weight: object) -> int | float:
    """Return ``weight`` when a trainer could multiply by it.

    The value must be an int or a float, not a bool, finite, greater than 0,
    and at most 1. ``1`` and ``1 / 3`` are returned unchanged. ``0``, a
    negative number, NaN, positive infinity, a bool, and a str raise
    ValueError before any row is scaled.
    """
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise ValueError("weight must be an int or a float")
    if isinstance(weight, float) and not math.isfinite(weight):
        raise ValueError("weight must be finite")
    if weight <= 0 or weight > 1:
        raise ValueError("weight must be greater than 0 and at most 1")
    return weight
