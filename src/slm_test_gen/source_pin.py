"""Require a git commit pin of 40 lowercase hex characters."""

from __future__ import annotations

_HEX = frozenset("0123456789abcdef")
_LENGTH = 40
_FORBIDDEN = frozenset("\n\r\x00")


def require_pin(pin: object) -> str:
    """Return ``pin`` unchanged when it is exactly 40 lowercase hex characters.

    A non-string, a blank pin, a short pin, an uppercase pin, or a pin that
    contains a newline, a carriage return, or a NUL raises ValueError.
    """
    if not isinstance(pin, str):
        raise ValueError("pin must be a string")
    if any(character in _FORBIDDEN for character in pin):
        raise ValueError("pin must not contain a newline, carriage return, or NUL")
    if pin.strip() == "":
        raise ValueError("pin must not be blank")
    if any(character.isupper() for character in pin):
        raise ValueError("pin must be lowercase hex")
    if len(pin) < _LENGTH:
        raise ValueError("pin must be 40 lowercase hex characters")
    if len(pin) != _LENGTH or any(character not in _HEX for character in pin):
        raise ValueError("pin must be exactly 40 lowercase hex characters")
    return pin
