"""Import-qualified search terms for one library.

Java and Kotlin search for an import line. Python searches for a from-import
and an import line. A bare word such as Agent is not a search term.
"""

from __future__ import annotations

_FORBIDDEN = ("\n", "\r", "\x00", '"')
_QUALIFIERS = {
    "java": "Java",
    "kotlin": "Kotlin",
    "python": "Python",
}


def import_terms(library: object, language: object) -> tuple[str, ...]:
    """Return the import-qualified terms for this library and language."""
    name, kind = _library_and_language(library, language)
    if kind == "python":
        terms = (f"from {name}", f"import {name}")
    else:
        terms = (f"import {name}",)
    for term in terms:
        require_search_term(term)
    return terms


def language_qualifier(language: object) -> str:
    """Return the language label placed on a code-search query."""
    _name, kind = _library_and_language("library", language)
    return _QUALIFIERS[kind]


def require_search_term(term: object) -> str:
    """Raise ValueError when a term cannot be sent to search.

    The check covers a non-string, a newline, a carriage return, a NUL, a
    double quote, and a bare word that is not an import line.
    """
    if not isinstance(term, str):
        raise ValueError("search term must be a string")
    if any(char in term for char in _FORBIDDEN):
        raise ValueError("search term contains a forbidden character")
    prefix, separator, body = term.partition(" ")
    if prefix not in {"import", "from"} or not separator or not body or " " in body:
        raise ValueError("search term must be import-qualified")
    return term


def has_forbidden(value: str) -> bool:
    """True when text contains a newline, carriage return, NUL, or double quote."""
    return any(char in value for char in _FORBIDDEN)


def _library_and_language(library: object, language: object) -> tuple[str, str]:
    if not isinstance(library, str) or not isinstance(language, str):
        raise ValueError("search term must be a string")
    if has_forbidden(library) or has_forbidden(language):
        raise ValueError("search term contains a forbidden character")
    name = library.strip()
    kind = language.strip().lower()
    if not name:
        raise ValueError("search term must be import-qualified")
    if kind not in _QUALIFIERS:
        raise ValueError("unsupported language")
    return name, kind
