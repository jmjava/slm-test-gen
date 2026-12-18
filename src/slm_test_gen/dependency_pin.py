"""Read the declared version of one library from build-file text.

A third-party caller is kept only when this version can be read. ``pom.xml``
uses the version on a dependency whose artifactId equals the library name.
``build.gradle`` and ``build.gradle.kts`` use a quoted version on a line that
contains the library name. ``pyproject.toml`` uses the version inside a
dependency string that starts with the library name. ``package.json`` uses
the string value of a ``dependencies`` or ``devDependencies`` entry whose
key equals the library name.

The version text is returned unchanged. A value that is not a string, a file
with no matching dependency, or a version that contains a newline, carriage
return, or NUL raises ValueError.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET

_VERSION_ASSIGN = re.compile(r"""version\s*[:=]\s*(['"])(.*?)\1""")
_OPERATORS = ("===", "==", "!=", "<=", ">=", "~=", ">", "<")
_NAME_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")


def read_dependency_pin(filename: str, text: str, library: str) -> str:
    """Return ``library``'s declared version in ``text``.

    ``filename`` selects the grammar by its base name: ``pom.xml``,
    ``build.gradle``, ``build.gradle.kts``, ``pyproject.toml``, or
    ``package.json``.
    """
    if not isinstance(text, str):
        raise ValueError("build file text must be a string")
    if not isinstance(library, str) or library == "":
        raise ValueError("library name must be a non-empty string")
    kind = _build_kind(filename)
    if kind == "pom":
        return _pom_version(text, library)
    if kind == "gradle":
        return _gradle_version(text, library)
    if kind == "package":
        return _package_json_version(text, library)
    return _pyproject_version(text, library)


def _build_kind(filename: str) -> str:
    if not isinstance(filename, str):
        raise ValueError("build file name must be a string")
    name = filename.replace("\\", "/").rsplit("/", 1)[-1]
    if name == "pom.xml":
        return "pom"
    if name in ("build.gradle", "build.gradle.kts"):
        return "gradle"
    if name == "pyproject.toml":
        return "pyproject"
    if name == "package.json":
        return "package"
    raise ValueError(f"unsupported build file {filename}")


def _missing(library: str) -> ValueError:
    return ValueError(f"no dependency declares {library}")


def _unchanged(version: str, library: str) -> str:
    if "\n" in version or "\r" in version or "\x00" in version:
        raise ValueError(
            f"version for {library} contains a newline, carriage return, or NUL"
        )
    return version


def _local_name(tag: str) -> str:
    if tag.startswith("{"):
        return tag.rsplit("}", 1)[-1]
    return tag


def _pom_version(text: str, library: str) -> str:
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise ValueError(f"no dependency declares {library}") from exc
    for node in root.iter():
        if _local_name(node.tag) != "dependency":
            continue
        artifact = ""
        version: str | None = None
        for child in list(node):
            name = _local_name(child.tag)
            if name == "artifactId" and artifact == "":
                artifact = child.text.strip() if isinstance(child.text, str) else ""
            elif name == "version" and version is None:
                version = child.text if isinstance(child.text, str) else ""
        if artifact == library and version:
            return _unchanged(version, library)
    raise _missing(library)


def _opens_quote(text: str, index: int) -> bool:
    if index == 0:
        return True
    previous = text[index - 1]
    return not (previous.isalnum() or previous == "_")


def _quote_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    index = 0
    limit = len(text)
    while index < limit:
        if text[index] not in "'\"" or not _opens_quote(text, index):
            index += 1
            continue
        quote = text[index]
        index += 1
        chars: list[str] = []
        while index < limit and text[index] != quote:
            chars.append(text[index])
            index += 1
        if index >= limit:
            break
        spans.append((index - len(chars) - 1, index, "".join(chars)))
        index += 1
    return spans


def _lines_covering(text: str, start: int, end: int) -> str:
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    if line_end < 0:
        line_end = len(text)
    return text[line_start:line_end]


def _gav_version(content: str, library: str) -> str | None:
    parts = content.split(":")
    if len(parts) >= 3 and parts[1] == library:
        return parts[2]
    return None


def _names_library(text: str, library: str) -> bool:
    """True when ``library`` is a whole name in ``text``, not a prefix of another."""
    start = 0
    while True:
        index = text.find(library, start)
        if index < 0:
            return False
        before_ok = index == 0 or text[index - 1] not in _NAME_CHARS
        after = index + len(library)
        after_ok = after == len(text) or text[after] not in _NAME_CHARS
        if before_ok and after_ok:
            return True
        start = index + 1


def _gradle_version(text: str, library: str) -> str:
    for start, end, content in _quote_spans(text):
        if not _names_library(_lines_covering(text, start, end), library):
            continue
        version = _gav_version(content, library)
        if version is not None:
            return _unchanged(version, library)
    for line in text.splitlines():
        if not _names_library(line, library):
            continue
        match = _VERSION_ASSIGN.search(line)
        if match is not None:
            return _unchanged(match.group(2), library)
    raise _missing(library)


def _starts_with_library(content: str, library: str) -> bool:
    if not content.startswith(library):
        return False
    if len(content) == len(library):
        return True
    return content[len(library)] in " \t[<>!=~%"


def _requirement_version(content: str, library: str) -> str | None:
    if not _starts_with_library(content, library):
        return None
    rest = content[len(library) :]
    if rest.startswith("["):
        close = rest.find("]")
        if close < 0:
            return None
        rest = rest[close + 1 :]
    rest = rest.lstrip(" \t")
    operator = next((item for item in _OPERATORS if rest.startswith(item)), None)
    if operator is None:
        return None
    rest = rest[len(operator) :].lstrip(" \t")
    version: list[str] = []
    for char in rest:
        if char in " \t,;":
            break
        version.append(char)
    if not version:
        return None
    return "".join(version)


def _pyproject_version(text: str, library: str) -> str:
    for _start, _end, content in _quote_spans(text):
        version = _requirement_version(content, library)
        if version is not None:
            return _unchanged(version, library)
    raise _missing(library)


def _package_json_version(text: str, library: str) -> str:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise _missing(library) from exc
    if not isinstance(data, dict):
        raise _missing(library)
    for section in ("dependencies", "devDependencies"):
        entries = data.get(section)
        if not isinstance(entries, dict) or library not in entries:
            continue
        version = entries[library]
        if not isinstance(version, str):
            raise ValueError(f"version for {library} is not a string")
        return _unchanged(version, library)
    raise _missing(library)
