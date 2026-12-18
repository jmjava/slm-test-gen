"""Return a version only when it is one exact declared version.

require_declared does not start a process or open a network connection.
The value must be a non-empty string of digits and dots, such as ``1.2.3``,
and it is returned unchanged. A non-string, an empty string, or a value
that contains a caret, a tilde, a star, a comma, a space, a newline, a
carriage return, or a NUL raises ValueError.
"""

from __future__ import annotations

_DIGITS_AND_DOTS = frozenset("0123456789.")


def require_declared(version: object) -> str:
    """Return ``version`` when it is one exact version of digits and dots.

    The string is not rewritten. A caret, tilde, star, comma, space, or
    any other character outside ASCII digits and dots is rejected.
    """
    if not isinstance(version, str):
        raise ValueError("version must be a string")
    if version == "" or any(char not in _DIGITS_AND_DOTS for char in version):
        raise ValueError("version must be a non-empty string of digits and dots")
    return version
