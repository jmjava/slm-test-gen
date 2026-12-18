"""Keep a caller only when the source imports the concept and calls it.

A non-string source or concept is refused. A newline, carriage return, or
NUL in either argument is refused before the text is scanned. A blank
concept is refused. A comment is not a call.
"""

from __future__ import annotations

import re

_JAVA_IMPORT = re.compile(
    r"\bimport\s+(?:static\s+)?(?:[A-Za-z_$][\w$]*\s*\.\s*)*([A-Za-z_$][\w$]*)\s*;"
)
_PY_FROM = re.compile(
    r"\bfrom\s+[A-Za-z_][\w]*(?:\s*\.\s*[A-Za-z_][\w]*)*\s+import\s+"
)
_NAME = re.compile(r"([A-Za-z_][\w]*)(?:\s+as\s+([A-Za-z_][\w]*))?")
_FROM_PREFIX = re.compile(r"\bfrom\s+[A-Za-z_][\w.]*\s+$")


def confirm_usage(source: str, concept: str) -> str:
    """Return ``concept`` when ``source`` imports it and calls it.

    ``source`` and ``concept`` must be strings and must not contain a
    newline, carriage return, or NUL. Those checks run before any import
    or call scan. A blank concept raises ValueError. The concept is
    confirmed for Java when an ``import`` ends in that simple name and a
    receiver with the first letter lowercased calls a method, as in
    ``client.run()`` for ``Client``. It is confirmed for Python when a
    ``from`` import binds that name and the name is called, as in
    ``Session()``. A mention that appears only in a comment does not count.
    """
    if type(source) is not str or type(concept) is not str:
        raise ValueError("source and concept must be strings")
    if _controlled(source) or _controlled(concept):
        raise ValueError("source and concept must not contain a newline, carriage return, or NUL")
    if concept.strip() == "":
        raise ValueError("concept must not be blank")
    code = _code_only(source)
    if _java_pair(code, concept) or _python_pair(code, concept):
        return concept
    raise ValueError("source must import and call the concept")


def _controlled(value: str) -> bool:
    return "\n" in value or "\r" in value or "\0" in value


def _code_only(source: str) -> str:
    """Drop comments and quoted text so a mention there is not a call."""
    kept: list[str] = []
    index = 0
    length = len(source)
    while index < length:
        if source.startswith("/*", index):
            end = source.find("*/", index + 2)
            if end < 0:
                break
            kept.append(" ")
            index = end + 2
            continue
        if source.startswith("//", index) or source[index] == "#":
            break
        if source[index] in "\"'":
            quote = source[index]
            if source.startswith(quote * 3, index):
                end = source.find(quote * 3, index + 3)
                if end < 0:
                    break
                kept.append(" ")
                index = end + 3
                continue
            index += 1
            while index < length and source[index] != quote:
                if source[index] == "\\":
                    index += 2
                    continue
                index += 1
            kept.append(" ")
            index = index + 1 if index < length else index
            continue
        kept.append(source[index])
        index += 1
    return "".join(kept)


def _java_pair(code: str, concept: str) -> bool:
    return _java_imports(code, concept) and _java_calls(code, concept)


def _python_pair(code: str, concept: str) -> bool:
    return _python_imports(code, concept) and _python_calls(code, concept)


def _java_imports(code: str, concept: str) -> bool:
    if re.fullmatch(r"[A-Za-z_$][\w$]*", concept) is None:
        return False
    for match in _JAVA_IMPORT.finditer(code):
        prefix = code[: match.start()]
        if _FROM_PREFIX.search(prefix) is not None:
            continue
        if match.group(1) == concept:
            return True
    return False


def _java_calls(code: str, concept: str) -> bool:
    if re.fullmatch(r"[A-Za-z_$][\w$]*", concept) is None:
        return False
    receiver = concept[0].lower() + concept[1:]
    pattern = rf"\b{re.escape(receiver)}\s*\.\s*[A-Za-z_$][\w$]*\s*\("
    return re.search(pattern, code) is not None


def _python_imports(code: str, concept: str) -> bool:
    if re.fullmatch(r"[A-Za-z_][\w]*", concept) is None:
        return False
    for match in _PY_FROM.finditer(code):
        if _import_list_has(code[match.end() :], concept):
            return True
    return False


def _import_list_has(rest: str, concept: str) -> bool:
    text = rest.lstrip()
    if text.startswith("("):
        close = text.find(")")
        text = text[1 : close if close >= 0 else len(text)]
    else:
        semi = text.find(";")
        if semi >= 0:
            text = text[:semi]
    for part in text.split(","):
        found = _NAME.match(part.strip())
        if found is None:
            continue
        original = found.group(1)
        alias = found.group(2)
        if original == concept or alias == concept:
            return True
    return False


def _python_calls(code: str, concept: str) -> bool:
    if re.fullmatch(r"[A-Za-z_][\w]*", concept) is None:
        return False
    return re.search(rf"\b{re.escape(concept)}\s*\(", code) is not None
