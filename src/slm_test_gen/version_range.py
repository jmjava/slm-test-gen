"""Return a version only when it matches an exact pin or a half-open range.

accept_version does not start a process or open a network connection.
A well-formed version that misses an exact pin or a half-open range raises
ValueError. A version that is not dotted numeric against a half-open range
raises ValueError. A non-string, a string containing a newline, carriage
return, or NUL, or a range that is not ``[lower,upper)`` with two dotted
numeric bounds raises ValueError.
"""

from __future__ import annotations

_RANGE_MARKS = frozenset("[](),")


def accept_version(version: object, spec: object) -> str:
    """Return ``version`` when it satisfies ``spec``.

    An exact spec matches only that same string. A Maven range such as
    ``[1.2,1.3)`` is inclusive of the lower bound and exclusive of the
    upper bound. Components compare as integers, and a shorter version
    is padded with zeros. A well-formed version outside that pin or range
    raises ValueError. A version that is not dotted numeric against a
    half-open range raises ValueError.
    """
    _require_text(version, "version")
    _require_text(spec, "spec")
    if _is_range(spec):
        lower, upper = _range_bounds(spec)
        candidate = _dotted_parts(version)
        if candidate is None:
            raise ValueError("version is not dotted numeric")
        if _compare(candidate, lower) >= 0 and _compare(candidate, upper) < 0:
            return version
        raise ValueError("version is outside the range")
    if version == spec:
        return version
    raise ValueError("version does not match the pin")


def _require_text(value: object, label: str) -> None:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    if "\n" in value or "\r" in value or "\0" in value:
        raise ValueError(f"{label} contains a newline, carriage return, or NUL")


def _is_range(spec: str) -> bool:
    return any(char in _RANGE_MARKS for char in spec)


def _range_bounds(spec: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if len(spec) < 5 or spec[0] != "[" or spec[-1] != ")":
        raise ValueError("range must be closed on the left and open on the right")
    body = spec[1:-1]
    if body.count(",") != 1:
        raise ValueError("range must be two dotted numeric versions")
    lower_text, upper_text = body.split(",", 1)
    lower = _dotted_parts(lower_text)
    upper = _dotted_parts(upper_text)
    if lower is None or upper is None:
        raise ValueError("range must be two dotted numeric versions")
    return lower, upper


def _dotted_parts(value: str) -> tuple[int, ...] | None:
    if not value:
        return None
    numbers: list[int] = []
    for part in value.split("."):
        if not part.isascii() or not part.isdigit():
            return None
        numbers.append(int(part))
    return tuple(numbers)


def _compare(left: tuple[int, ...], right: tuple[int, ...]) -> int:
    width = max(len(left), len(right))
    left_parts = left + (0,) * (width - len(left))
    right_parts = right + (0,) * (width - len(right))
    if left_parts < right_parts:
        return -1
    if left_parts > right_parts:
        return 1
    return 0
