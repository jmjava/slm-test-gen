"""Require an import-qualified search term.

A Java or Kotlin import line and a Python import are accepted. A bare word
is not a search term. Invalid terms raise before any search string is built.
This module does not call a runner.
"""

from __future__ import annotations

_FORBIDDEN = ("\n", "\r", "\x00", '"')
_KEYWORDS = frozenset({"import", "from"})


def require_term(term: object) -> str:
    """Return ``term`` when it is an import-qualified search term.

    Accepted forms are ``import com.embabel.agent``, ``from drivine``, and
    ``import drivine``. A non-string, a blank term, or a term that contains a
    newline, a carriage return, a NUL, or a double quote raises ValueError
    before a search string is built. A bare word such as ``Agent`` raises
    ValueError. No runner is called.
    """
    if not isinstance(term, str):
        raise ValueError("search term must be a string")
    if any(character in term for character in _FORBIDDEN):
        raise ValueError("search term contains a forbidden character")
    if term.strip() == "":
        raise ValueError("search term is blank")
    keyword, separator, body = term.partition(" ")
    if (
        keyword not in _KEYWORDS
        or separator != " "
        or body == ""
        or any(character.isspace() for character in body)
    ):
        raise ValueError("search term must be import-qualified")
    return term
