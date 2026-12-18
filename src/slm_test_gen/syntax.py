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

_CALL_NODES = {
    ".java": {"method_invocation", "object_creation_expression"},
    ".kt": {"call_expression"},
    ".kts": {"call_expression"},
    ".py": {"call"},
    ".ts": {"call_expression", "new_expression"},
    ".tsx": {"call_expression", "new_expression"},
    ".js": {"call_expression", "new_expression"},
}

# Methods every object already has. Calling one does not use the concept.
_OBJECT_METHODS = frozenset({
    "toString",
    "hashCode",
    "equals",
    "getClass",
    "notify",
    "notifyAll",
    "wait",
    "clone",
    "finalize",
})

_SCOPE_NODES = {
    "method_declaration",
    "constructor_declaration",
    "function_declaration",
    "function_definition",
    "method_definition",
    "arrow_function",
}

_CLASS_NODES = {
    "class_declaration",
    "object_declaration",
    "interface_declaration",
    "enum_declaration",
    "annotation_type_declaration",
}

_JAVA_TYPE_NODES = {
    "type_identifier",
    "generic_type",
    "scoped_type_identifier",
    "array_type",
    "integral_type",
    "floating_point_type",
    "boolean_type",
    "void_type",
}

_CHAIN_SKIP = {".", "::", "?.", "?", "optional_chain"}

# Unbound ``Client.foo()`` is a static call, not an instance call.
_STATIC = "\x00static"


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


def caller_span(source: str, suffix: str, label: str) -> str | None:
    """Smallest declaration in ``source`` for which ``answer_uses`` is true.

    A leading license comment and a declaration that only mentions the label
    stay out. ``None`` means this suffix has no parser, or no declaration
    calls the label.
    """
    name = _bare_label(label)
    parser = _parser(suffix)
    if parser is None or not name:
        return None
    tree = parser.parse(source.encode("utf-8"))
    hits = []

    def walk(node) -> None:
        if node.type in _decl_names(suffix):
            snippet = node.text
            if isinstance(snippet, bytes):
                text = snippet.decode("utf-8", errors="replace")
                if text.strip() and answer_uses(text, suffix, label):
                    hits.append(node)
        for child in node.children:
            walk(child)

    walk(tree.root_node)
    if not hits:
        return None
    node = min(hits, key=lambda item: item.end_byte - item.start_byte)
    snippet = node.text
    if not isinstance(snippet, bytes):
        return None
    text = snippet.decode("utf-8", errors="replace")
    return text if text.strip() else None


def caller_span_with_imports(source: str, suffix: str, label: str) -> str | None:
    """``caller_span`` preceded by the import lines that declaration uses.

    ``caller_span`` itself still returns only the declaration. A license
    header is left out. Java and Kotlin keep an import whose simple name is
    an identifier in the span, and a star import because those names cannot
    be checked. An import whose name does not appear in the span is dropped.
    Python keeps an import or from-import line whose imported name is an
    identifier in the span. TypeScript keeps an import line whose imported
    name is an identifier in the span.
    """
    span = caller_span(source, suffix, label)
    if span is None:
        return None
    kept = _imports_for_span(source, suffix, span)
    if not kept:
        return span
    return "\n".join(kept) + "\n\n" + span


def _imports_for_span(source: str, suffix: str, span: str) -> list[str]:
    suffix = suffix.lower()
    parser = _parser(suffix)
    if parser is None:
        return []
    names = _span_identifiers(span, suffix)
    tree = parser.parse(source.encode("utf-8"))
    kept: list[str] = []

    def walk(node) -> None:
        if node.type in _IMPORT_NODES.get(suffix, ()):
            if _import_needed(node, suffix, names):
                text = _node_text(node).strip()
                if text:
                    kept.append(text)
            return
        for child in node.children:
            walk(child)

    walk(tree.root_node)
    return kept


def _span_identifiers(span: str, suffix: str) -> set[str]:
    parser = _parser(suffix)
    if parser is None:
        return set()
    tree = parser.parse(span.encode("utf-8"))
    found: set[str] = set()

    def walk(node) -> None:
        if node.type in _NAME_TYPES:
            text = _node_text(node)
            if text:
                found.add(text)
            return
        for child in node.children:
            walk(child)

    walk(tree.root_node)
    return found


def _import_needed(node, suffix: str, names: set[str]) -> bool:
    if suffix == ".java":
        if _contains_type(node, {"asterisk"}):
            return True
        simple = _last_identifier(node)
        return bool(simple) and simple in names
    if suffix in {".kt", ".kts"}:
        if _contains_type(node, {"*"}):
            return True
        simple = _kotlin_simple_name(node)
        return bool(simple) and simple in names
    if suffix == ".py":
        return any(name in names for name in _python_imported_names(node))
    if suffix in {".ts", ".tsx", ".js"}:
        return any(name in names for name in _ts_imported_names(node))
    return False


def _kotlin_simple_name(node) -> str:
    alias = _name_after_as(node)
    if alias:
        return alias
    for child in node.children:
        if child.type == "qualified_identifier":
            return _last_identifier(child)
    return ""


def _python_imported_names(node) -> list[str]:
    if node.type == "import_statement":
        found = []
        for child in node.children:
            if child.type == "dotted_name":
                first = _first_identifier(child)
                if first:
                    found.append(first)
            elif child.type == "aliased_import":
                alias = _name_after_as(child)
                if alias:
                    found.append(alias)
        return found
    if node.type != "import_from_statement":
        return []
    found = []
    past_import = False
    for child in node.children:
        if child.type == "import":
            past_import = True
            continue
        if not past_import:
            continue
        if child.type == "dotted_name":
            name = _last_identifier(child)
            if name:
                found.append(name)
        elif child.type == "aliased_import":
            alias = _name_after_as(child)
            if alias:
                found.append(alias)
    return found


def _ts_imported_names(node) -> list[str]:
    found: list[str] = []

    def walk(item) -> None:
        if item.type == "import_specifier":
            alias = _name_after_as(item)
            found.append(alias or _first_identifier(item))
            return
        if item.type == "namespace_import":
            alias = _name_after_as(item)
            if alias:
                found.append(alias)
            return
        if item.type == "string":
            return
        if item.type == "identifier":
            text = _node_text(item)
            if text:
                found.append(text)
            return
        for child in item.children:
            walk(child)

    walk(node)
    return [name for name in found if name]


def _name_after_as(node) -> str:
    saw_as = False
    for child in node.children:
        if child.type == "as":
            saw_as = True
            continue
        if saw_as and child.type in _NAME_TYPES:
            return _node_text(child)
    return ""


def _first_identifier(node) -> str:
    found = _identifier_texts(node)
    return found[0] if found else ""


def _last_identifier(node) -> str:
    found = _identifier_texts(node)
    return found[-1] if found else ""


def _identifier_texts(node) -> list[str]:
    found: list[str] = []

    def walk(item) -> None:
        if item.type in _NAME_TYPES:
            text = _node_text(item)
            if text:
                found.append(text)
            return
        for child in item.children:
            walk(child)

    walk(node)
    return found


def _contains_type(node, kinds: set[str]) -> bool:
    if node.type in kinds:
        return True
    return any(_contains_type(child, kinds) for child in node.children)


_IMPORT_NODES = {
    ".java": {"import_declaration"},
    ".kt": {"import"},
    ".kts": {"import"},
    ".py": {"import_statement", "import_from_statement"},
    ".ts": {"import_statement"},
    ".tsx": {"import_statement"},
    ".js": {"import_statement"},
}


def answer_uses(source: str, suffix: str, label: str) -> bool:
    """True when ``source`` parses and a call uses ``label``.

    A call counts when it constructs the concept (``new Client()``), calls a
    static or companion member (``Client.foo()``), or calls a method on a
    receiver typed as the concept (``c.run()`` after ``Client c``, including
    ``this.client.run()`` when ``client`` is a field). ``toString``,
    ``hashCode``, ``equals``, ``getClass``, ``notify``, ``notifyAll``,
    ``wait``, ``clone``, and ``finalize`` do not count. A cast, a class
    literal, a comment, a string, or a renamed identifier does not count. A
    parameter that is never called does not count. A generic counts only when
    its outer type is the concept, so ``List<Client>`` does not. The project's
    own tests remain the standard this function does not run.
    """
    name = _bare_label(label)
    suffix = suffix.lower()
    parser = _parser(suffix)
    if parser is None or not name or not source.strip():
        return False
    tree = parser.parse(source.encode("utf-8"))
    if tree.root_node.has_error:
        return False
    fields: dict[str, str] = {}
    found: list[object] = []

    def collect(node, in_function: bool) -> None:
        if node.type in _CLASS_NODES:
            in_function = False
        if node.type in _SCOPE_NODES:
            in_function = True
        if _is_field_decl(node, suffix, in_function):
            for ident, type_name in _bindings(node, suffix):
                fields[ident] = type_name
        for child in node.children:
            collect(child, in_function)

    def walk(node, scope: dict[str, str], in_function: bool) -> None:
        if node.type in _CLASS_NODES:
            in_function = False
            scope = dict(scope)
        if node.type in _SCOPE_NODES:
            in_function = True
            scope = dict(scope)
        if not _is_field_decl(node, suffix, in_function):
            for ident, type_name in _bindings(node, suffix):
                scope[ident] = type_name
        if node.type in _CALL_NODES.get(suffix, ()) and _concept_call(node, suffix, name, scope, fields):
            found.append(node)
        for child in node.children:
            walk(child, scope, in_function)

    collect(tree.root_node, False)
    walk(tree.root_node, {}, False)
    return bool(found)


def _is_field_decl(node, suffix: str, in_function: bool) -> bool:
    if suffix == ".java":
        return node.type == "field_declaration"
    if suffix in {".kt", ".kts"}:
        if node.type == "class_parameter":
            return any(child.type in {"val", "var"} for child in node.children)
        return node.type == "variable_declaration" and not in_function
    if suffix in {".ts", ".tsx", ".js"}:
        if node.type == "public_field_definition":
            return True
        return node.type == "variable_declarator" and not in_function
    return False


def _bindings(node, suffix: str) -> list[tuple[str, str]]:
    if suffix == ".java":
        return _java_bindings(node)
    if suffix in {".kt", ".kts"}:
        return _kotlin_bindings(node)
    if suffix in {".ts", ".tsx", ".js"}:
        return _ts_bindings(node)
    return []


def _java_bindings(node) -> list[tuple[str, str]]:
    if node.type not in {"field_declaration", "local_variable_declaration", "formal_parameter", "spread_parameter"}:
        return []
    type_name = ""
    names: list[str] = []
    for child in node.children:
        if child.type in _JAVA_TYPE_NODES and not type_name:
            type_name = _outer_type_name(child)
        elif child.type == "variable_declarator":
            for part in child.children:
                if part.type == "identifier":
                    names.append(_node_text(part))
                    break
        elif child.type == "identifier" and node.type in {"formal_parameter", "spread_parameter"}:
            names.append(_node_text(child))
    if not type_name:
        return []
    return [(ident, type_name) for ident in names if ident and ident != type_name]


def _kotlin_bindings(node) -> list[tuple[str, str]]:
    if node.type == "class_parameter" and not any(child.type in {"val", "var"} for child in node.children):
        return []
    if node.type not in {"variable_declaration", "parameter", "class_parameter"}:
        return []
    ident = ""
    type_name = ""
    for child in node.children:
        if child.type == "identifier" and not ident:
            ident = _node_text(child)
        elif child.type == "user_type":
            type_name = _outer_type_name(child)
    if ident and type_name and ident != type_name:
        return [(ident, type_name)]
    return []


def _ts_bindings(node) -> list[tuple[str, str]]:
    if node.type not in {"required_parameter", "optional_parameter", "variable_declarator", "public_field_definition"}:
        return []
    ident = ""
    type_name = ""
    for child in node.children:
        if child.type in {"identifier", "property_identifier"} and not ident:
            ident = _node_text(child)
        elif child.type == "type_annotation":
            type_name = _outer_type_name(child)
    if ident and type_name and ident != type_name:
        return [(ident, type_name)]
    return []


def _outer_type_name(type_node) -> str:
    """Outer type only. ``List<Client>`` is ``List``, and ``Client<String>`` is ``Client``."""
    if type_node is None:
        return ""
    if type_node.type in _NAME_TYPES:
        return _node_text(type_node)
    if type_node.type in {"generic_type", "user_type", "type_annotation"}:
        for child in type_node.children:
            if child.type in {":", "?"}:
                continue
            found = _outer_type_name(child)
            if found:
                return found
        return ""
    if type_node.type == "scoped_type_identifier":
        found = ""
        for child in type_node.children:
            if child.type in _NAME_TYPES:
                found = _node_text(child)
        return found
    return ""


def _concept_call(node, suffix: str, name: str, scope: dict[str, str], fields: dict[str, str]) -> bool:
    if suffix == ".java":
        return _java_call(node, name, scope, fields)
    if suffix in {".kt", ".kts"}:
        return _kotlin_call(node, name, scope, fields)
    if suffix in {".ts", ".tsx", ".js"}:
        return _ts_call(node, name, scope, fields)
    return _mentions(node, name)


def _java_call(node, name: str, scope: dict[str, str], fields: dict[str, str]) -> bool:
    if node.type == "object_creation_expression":
        for child in node.children:
            if child.type in _JAVA_TYPE_NODES:
                return _outer_type_name(child) == name
        return False
    if node.type != "method_invocation":
        return False
    parts = _chain_parts(node, stop="argument_list")
    if len(parts) < 2 or parts[-1].type != "identifier":
        return False
    return _receiver_call(parts[0], _node_text(parts[-1]), name, scope, fields)


def _kotlin_call(node, name: str, scope: dict[str, str], fields: dict[str, str]) -> bool:
    if node.type != "call_expression":
        return False
    callee = None
    for child in node.children:
        if child.type in {"value_arguments", "annotated_lambda", "lambda_literal", "call_suffix"}:
            continue
        callee = child
        break
    if callee is None:
        return False
    if callee.type == "identifier":
        return _node_text(callee) == name
    if callee.type != "navigation_expression" or _punctuation(callee) == "::":
        return False
    method_name, receiver = _chain_ends(callee)
    if receiver is None or not method_name:
        return False
    return _receiver_call(receiver, method_name, name, scope, fields)


def _ts_call(node, name: str, scope: dict[str, str], fields: dict[str, str]) -> bool:
    if node.type == "new_expression":
        for child in node.children:
            if child.type in _NAME_TYPES:
                return _node_text(child) == name
            if child.type == "member_expression":
                constructed, _ = _chain_ends(child)
                return constructed == name
        return False
    if node.type != "call_expression":
        return False
    callee = None
    for child in node.children:
        if child.type == "arguments":
            break
        callee = child
        break
    if callee is None or callee.type != "member_expression":
        return False
    method_name, receiver = _chain_ends(callee)
    if receiver is None or not method_name:
        return False
    return _receiver_call(receiver, method_name, name, scope, fields)


def _receiver_call(receiver, method_name: str, name: str, scope: dict[str, str], fields: dict[str, str]) -> bool:
    recv_type = _expr_type(receiver, name, scope, fields)
    if recv_type == _STATIC:
        return True
    if recv_type == name and method_name not in _OBJECT_METHODS:
        return True
    return False


def _expr_type(node, name: str, scope: dict[str, str], fields: dict[str, str]) -> str:
    if node.type in _NAME_TYPES:
        ident = _node_text(node)
        if ident in scope:
            return scope[ident]
        if ident in fields:
            return fields[ident]
        if ident == name:
            return _STATIC
        return ""
    if node.type == "field_access":
        return _member_type(node, fields)
    if node.type == "navigation_expression":
        if _punctuation(node) == "::":
            return ""
        return _member_type(node, fields)
    if node.type == "member_expression":
        return _member_type(node, fields)
    if node.type == "object_creation_expression":
        for child in node.children:
            if child.type in _JAVA_TYPE_NODES:
                return _outer_type_name(child)
        return ""
    if node.type == "new_expression":
        for child in node.children:
            if child.type in _NAME_TYPES:
                return _node_text(child)
        return ""
    return ""


def _member_type(node, fields: dict[str, str]) -> str:
    field_name, owner = _chain_ends(node)
    if owner is None or owner.type not in {"this", "this_expression"}:
        return ""
    return fields.get(field_name, "")


def _chain_parts(node, stop: str) -> list:
    parts = []
    for child in node.children:
        if child.type == stop:
            break
        if child.type in _CHAIN_SKIP or child.type == "type_arguments":
            continue
        parts.append(child)
    return parts


def _chain_ends(node) -> tuple[str, object]:
    kids = [child for child in node.children if child.type not in _CHAIN_SKIP and child.type != "type_arguments"]
    if len(kids) < 2:
        return "", None
    return _node_text(kids[-1]), kids[0]


def _punctuation(node) -> str:
    for child in node.children:
        if child.type in {".", "::", "?.", "?"}:
            return child.type
    return ""


def _node_text(node) -> str:
    snippet = node.text
    if not isinstance(snippet, bytes):
        return ""
    return snippet.decode("utf-8", errors="replace")


def call_hole(source: str, suffix: str, label: str) -> tuple[str, str] | None:
    """Blank one use of ``label`` inside its caller span.

    The pair is the span with that use replaced by ``____``, and the text that
    was removed. The removed text is longer than the bare label, so the prompt
    can still name the concept, and shorter than the span, so the blank is a
    use rather than the whole caller. ``None`` means there is no such use.
    """
    span = caller_span(source, suffix, label)
    name = _bare_label(label)
    parser = _parser(suffix)
    if span is None or parser is None or not name:
        return None
    tree = parser.parse(span.encode("utf-8"))
    calls = []
    longer = []

    def walk(node) -> None:
        snippet = node.text
        text = snippet.decode("utf-8", errors="replace") if isinstance(snippet, bytes) else ""
        stripped = text.strip()
        if (
            stripped
            and stripped != span.strip()
            and len(stripped) > len(name)
            and _mentions(node, name)
        ):
            longer.append(node)
            if node.type in _CALL_NODES.get(suffix.lower(), ()):
                calls.append(node)
        for child in node.children:
            walk(child)

    walk(tree.root_node)
    pool = calls or longer
    if not pool:
        return None
    node = min(pool, key=lambda item: item.end_byte - item.start_byte)
    snippet = node.text
    if not isinstance(snippet, bytes):
        return None
    answer = snippet.decode("utf-8", errors="replace")
    if not answer.strip() or answer.strip() == span.strip() or answer not in span:
        return None
    cloze = span.replace(answer, "____")
    if "____" not in cloze or answer in cloze:
        return None
    return cloze, answer


def _mentions(node, name: str) -> bool:
    if node.type in _NAME_TYPES and node.text:
        return node.text.decode("utf-8", errors="replace") == name
    return any(_mentions(child, name) for child in node.children)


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
