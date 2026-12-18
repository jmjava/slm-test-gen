"""The response-only training format is retired.

require_chat_row returns a dict that already has a messages list. A row
that is not a dict raises ValueError. A row whose only text field is
completion, response, or text, and that has no messages list, raises
ValueError naming the retired response-only format. Roles inside
messages are not checked.
"""

from __future__ import annotations

_RESPONSE_ONLY_FIELDS = frozenset({"completion", "response", "text"})


def _text_fields(row: dict) -> set[str]:
    fields: set[str] = set()
    for key, value in row.items():
        if key in _RESPONSE_ONLY_FIELDS or isinstance(value, str):
            fields.add(key)
    return fields


def require_chat_row(row: dict) -> dict:
    """Return a chat row unchanged when it has a messages list.

    A non-dict raises ValueError. A row with no messages list whose only
    text field is completion, response, or text raises ValueError and
    names the retired response-only format. A messages list is returned
    unchanged; roles inside it are not checked.
    """
    if not isinstance(row, dict):
        raise ValueError("row must be a dict")
    if isinstance(row.get("messages"), list):
        return row
    text_fields = _text_fields(row)
    if len(text_fields) == 1 and text_fields <= _RESPONSE_ONLY_FIELDS:
        raise ValueError("response-only training format is retired")
    raise ValueError("chat row requires a messages list")
