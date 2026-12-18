"""Scale a loss by a row weight."""

from __future__ import annotations

import math

from slm_test_gen.weight_check import require_weight


def weighted_loss(loss: object, weight: object) -> int | float:
    """Return ``loss`` multiplied by a row ``weight``.

    ``weight`` must pass ``require_weight``. ``loss`` must be an int or a
    float, not a bool, finite, and at least 0. A NaN loss, a negative loss,
    or a bool loss raises ValueError before the multiplication.
    """
    if isinstance(loss, bool) or not isinstance(loss, (int, float)):
        raise ValueError("loss must be an int or a float")
    if isinstance(loss, float) and not math.isfinite(loss):
        raise ValueError("loss must be finite")
    if loss < 0:
        raise ValueError("loss must be at least 0")
    return loss * require_weight(weight)
