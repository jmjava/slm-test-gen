"""Keep a concept only when its declaration parses as its own tree."""

from __future__ import annotations

from pathlib import Path

_PARSERS: dict[str, object] = {}

_DECL = {
    ".java": {
        "class_declaration",
        "interface_declaration",
        "enum_declaration",
        "record_declaration",
        "annotation_type_declaration",
        "method_declaration",
        "constructor_declaration",
    },
    ".kt": {"class_declaration", "object_declaration", "function_declaration", "property_declaration", "type_alias"},
    ".kts": {"class_declaration", "object_declaration", "function_declaration", "property_declaration", "type_alias"},
    ".py": {"class_definition", "function_definition"},
    ".ts": {"class_declaration", "function_declaration", "interface_declaration", "type_alias_declaration", "enum_declaration", "method_definition"},
    ".tsx": {"class_declaration", "function_declaration", "interface_declaration", "type_alias_declaration", "enum_declaration", "method_definition"},
    ".js": {"class_declaration", "function_declaration", "method_definition"},
}

_NAME_TYPES = {"identifier", "type_identifier", "simple_identifier", "property_identifier"}


def concept_file(sources: Path, concept: dict) -> Path | None:
    source = str(concept.get("source") or "")
    relative = str(concept.get("source_file") or "").replace("\\", "/").lstrip("./")
    if not relative:
        return None
    path = sources / source / relative if source else sources / relative
    return path if path.is_file() else None


def parses_on_its_own(sources: Path, concept: dict) -> bool:
    """True when the named declaration reparses with no syntax error."""
    path = concept_file(sources, concept)
    if path is None:
        return False
    text = declaration_text(
        path.read_bytes(),
        path.suffix.lower(),
        str(concept.get("label") or ""),
        _line(str(concept.get("source_location") or "")),
    )
    return text is not None


def declaration_text(source: bytes, suffix: str, label: str, line: int | None) -> str | None:
    parser = _parser(suffix)
    if parser is None:
        return None
    wanted = _decl_names(suffix)
    name = _bare_label(label)
    if not name:
        return None
    tree = parser.parse(source)
    found = []

    def walk(node) -> None:
        if node.type in wanted and _node_name(node) == name:
            if line is None or node.start_point[0] <= line <= node.end_point[0]:
                found.append(node)
        for child in node.children:
            walk(child)

    walk(tree.root_node)
    if not found and line is not None:
        def walk_any(node) -> None:
            if node.type in wanted and _node_name(node) == name:
                found.append(node)
            for child in node.children:
                walk_any(child)

        walk_any(tree.root_node)
    if not found:
        return None
    node = min(found, key=lambda item: item.end_byte - item.start_byte)
    snippet = node.text
    if not isinstance(snippet, bytes) or not _reparses(parser, snippet):
        return None
    return snippet.decode("utf-8", errors="replace")


def _reparses(parser, snippet: bytes) -> bool:
    again = parser.parse(snippet)
    bad = []

    def walk(node) -> None:
        if node.type == "ERROR" or node.is_missing or node.has_error:
            bad.append(node.type)
            return
        for child in node.children:
            walk(child)

    walk(again.root_node)
    return not bad and not again.root_node.has_error


def _parser(suffix: str):
    suffix = suffix.lower()
    if suffix not in _DECL:
        return None
    cached = _PARSERS.get(suffix)
    if cached is not None:
        return cached
    from tree_sitter import Language, Parser

    module = _module(suffix)
    if module is None:
        return None
    parser = Parser(Language(module))
    _PARSERS[suffix] = parser
    return parser


def _module(suffix: str):
    if suffix == ".java":
        import tree_sitter_java as language

        return language.language()
    if suffix in {".kt", ".kts"}:
        import tree_sitter_kotlin as language

        return language.language()
    if suffix == ".py":
        import tree_sitter_python as language

        return language.language()
    if suffix in {".ts", ".tsx"}:
        import tree_sitter_typescript as language

        return language.language_tsx() if suffix == ".tsx" else language.language_typescript()
    if suffix == ".js":
        import tree_sitter_javascript as language

        return language.language()
    return None


def _decl_names(suffix: str) -> set[str]:
    return _DECL.get(suffix.lower(), set())


def _bare_label(label: str) -> str:
    text = label.strip()
    if text.startswith("."):
        text = text[1:]
    if text.endswith("()"):
        text = text[:-2]
    return text.strip()


def _node_name(node) -> str:
    for child in node.children:
        if child.type in _NAME_TYPES and child.text:
            return child.text.decode("utf-8", errors="replace")
    return ""


def _line(location: str) -> int | None:
    text = location.strip()
    if text[:1] in {"L", "l"}:
        text = text[1:]
    if not text.isdigit():
        return None
    number = int(text)
    if number < 1:
        return None
    return number - 1
