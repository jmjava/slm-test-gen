"""Require system, user, then assistant."""

from __future__ import annotations

_ROLES = ("system", "user", "assistant")


def require_roles(row: dict) -> dict:
    """Return the row when messages are system, user, and assistant.

    messages must be a list of exactly three dicts. The roles must be
    system, user, and assistant, in that order. Each content value must
    be a non-empty string. A missing messages list, a wrong role, a
    non-string content, or a blank content raises ValueError. A
    completion field is not checked.
    """
    if not isinstance(row, dict):
        raise ValueError("row must be a dict")
    if "messages" not in row or not isinstance(row["messages"], list):
        raise ValueError("chat row requires a messages list")
    messages = row["messages"]
    if len(messages) != len(_ROLES):
        raise ValueError("messages must be system, user, and assistant")
    for index, expected in enumerate(_ROLES):
        message = messages[index]
        if not isinstance(message, dict):
            raise ValueError("each message must be a dict")
        if message.get("role") != expected:
            raise ValueError("roles must be system, user, and assistant")
        content = message.get("content")
        if not isinstance(content, str):
            raise ValueError("content must be a string")
        if content.strip() == "":
            raise ValueError("content is blank")
    return row
