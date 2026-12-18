"""Admission gate. The same checks run for every domain pack."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from slm_test_gen.corpus import Document, duplicate_hits
from slm_test_gen.oracles import run_oracles
from slm_test_gen.pack import Candidate, Pack
from slm_test_gen.syntax import _CLASS_NODES, _SCOPE_NODES, _bare_label, _parser
from slm_test_gen.writers import write_holdout

# A local rename must stay an identifier. These spellings are not locals.
_KEYWORDS = frozenset({
    "abstract", "assert", "boolean", "break", "byte", "case", "catch", "char",
    "class", "const", "continue", "default", "do", "double", "else", "enum",
    "extends", "false", "final", "finally", "float", "for", "goto", "if",
    "implements", "import", "instanceof", "int", "interface", "long", "native",
    "new", "null", "package", "permits", "private", "protected", "public",
    "record", "return", "sealed", "short", "static", "strictfp", "super",
    "switch", "synchronized", "this", "throw", "throws", "transient", "true",
    "try", "var", "void", "volatile", "when", "while", "yield",
})
_LOCAL_DECLS = {"formal_parameter", "spread_parameter", "catch_formal_parameter"}


@dataclass(frozen=True)
class Admission:
    domain: str
    task_id: str
    split: str
    source_pin: str
    prompt_hash: str
    admitted: bool
    reasons: tuple[str, ...]
    good_status: str
    bad_status: str
    duplicate_hits: tuple[str, ...]
    output_path: str


def admit(
    candidate: Candidate,
    pack: Pack,
    corpus: list[Document],
    out_dir: Path,
    *,
    threshold: float,
    allow_empty_corpus: bool,
    records_dir: Path | None = None,
) -> Admission:
    reasons: list[str] = []
    hits: list[str] = []
    if candidate.domain != pack.domain:
        reasons.append(f"domain is {candidate.domain}; pack is {pack.domain}")
    if candidate.split != "test":
        reasons.append("split is training; holdout admission takes the test split")
    if not corpus and not allow_empty_corpus:
        reasons.append("training corpus is empty")
    if corpus:
        hits = duplicate_hits(candidate.prompt, corpus, threshold)
        if hits:
            reasons.append("near-duplicate of training")
    reasons.extend(answer_leaks(candidate))
    good_dir = candidate.root / "known_good"
    bad_dir = candidate.root / "known_bad"
    good_status = "missing"
    bad_status = "missing"
    if _files(good_dir):
        good = run_oracles(pack, candidate, good_dir)
        good_status = good.status
        if good.status != "pass":
            reasons.append(f"known_good {good.status}: {good.detail}")
        else:
            renamed = _renamed_local_reason(pack, candidate, good_dir)
            if renamed:
                reasons.append(renamed)
    else:
        reasons.append("known_good has no files")
    if _files(bad_dir):
        bad = run_oracles(pack, candidate, bad_dir)
        bad_status = bad.status
        if bad.status == "pass":
            reasons.append("known_bad passed the oracle")
        elif bad.status != "fail":
            reasons.append(f"known_bad {bad.status}: {bad.detail}")
    else:
        reasons.append("known_bad has no files")

    output = ""
    admitted = not reasons
    if admitted:
        try:
            written = write_holdout(pack.writer, candidate, out_dir)
            output = str(written)
        except Exception as exc:
            admitted = False
            reasons.append(f"writer failed: {exc}")
    record = Admission(
        domain=candidate.domain,
        task_id=candidate.task_id,
        split=candidate.split,
        source_pin=candidate.source_pin,
        prompt_hash=hashlib.sha256(candidate.prompt.encode("utf-8")).hexdigest(),
        admitted=admitted,
        reasons=tuple(reasons),
        good_status=good_status,
        bad_status=bad_status,
        duplicate_hits=tuple(hits),
        output_path=output,
    )
    _write_record(record, records_dir or (out_dir.parent / "admissions"))
    return record


def answer_leaks(candidate: Candidate) -> list[str]:
    prompt = candidate.prompt
    found: list[str] = []
    for answer in _expected_contents(candidate.spec):
        if _answer_in_prompt(prompt, answer):
            found.append("prompt contains expected_content")
            break
    for item in candidate.raw.get("leak_strings") or []:
        if isinstance(item, str) and item and item in prompt:
            found.append("prompt contains leak_string")
            break
    good = candidate.root / "known_good"
    if good.is_dir():
        for path in sorted(item for item in good.rglob("*") if item.is_file()):
            text = path.read_text(encoding="utf-8", errors="replace").strip()
            if len(text) >= 80 and text in prompt:
                found.append(f"prompt contains {path.name}")
                break
    return found


def _answer_in_prompt(prompt: str, answer: str) -> bool:
    if not answer:
        return False
    if len(answer) >= 8 and answer in prompt:
        return True
    stripped = answer.strip()
    if stripped and len(stripped) >= 8 and stripped in prompt:
        return True
    if not stripped:
        return False
    return stripped in {line.strip() for line in prompt.splitlines()}


def _expected_contents(spec: dict) -> list[str]:
    found: list[str] = []
    checks = spec.get("checks")
    if isinstance(checks, list):
        for check in checks:
            if isinstance(check, dict) and isinstance(check.get("expected_content"), str):
                found.append(check["expected_content"])
    return found


def _files(directory: Path) -> bool:
    return directory.is_dir() and any(path.is_file() for path in directory.rglob("*"))


def _renamed_local_reason(pack: Pack, candidate: Candidate, good_dir: Path) -> str | None:
    """Reject when a local rename fails the same oracle. None when no local can be renamed."""
    rewritten = _rewrite_known_good(candidate, good_dir)
    if rewritten is None:
        return None
    try:
        outcome = run_oracles(pack, candidate, rewritten)
    finally:
        shutil.rmtree(rewritten, ignore_errors=True)
    if outcome.status != "pass":
        return f"renamed local failed: {outcome.detail}"
    return None


def _rewrite_known_good(candidate: Candidate, good_dir: Path) -> Path | None:
    concepts = _concept_names(candidate)
    files = sorted(path for path in good_dir.rglob("*") if path.is_file())
    chosen: Path | None = None
    new_text = ""
    for path in files:
        relative = path.relative_to(good_dir).as_posix()
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            continue
        renamed = _rename_local(text, _answer_suffix(candidate, relative, path), concepts)
        if renamed is not None and renamed != text:
            chosen = path
            new_text = renamed
            break
    if chosen is None:
        return None
    temp = Path(tempfile.mkdtemp(prefix="slm-renamed-local-"))
    for path in files:
        relative = path.relative_to(good_dir)
        dest = temp / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        if path == chosen:
            dest.write_text(new_text, encoding="utf-8")
        else:
            shutil.copyfile(path, dest)
    return temp


def _concept_names(candidate: Candidate) -> set[str]:
    names: set[str] = set()
    topic = _bare_label(candidate.topic) if candidate.topic else ""
    if topic:
        names.add(topic)
    checks = candidate.spec.get("checks")
    if isinstance(checks, list):
        for check in checks:
            if not isinstance(check, dict) or check.get("type") != "uses_concept":
                continue
            label = check.get("label")
            if isinstance(label, str):
                bare = _bare_label(label)
                if bare:
                    names.add(bare)
    return names


def _answer_suffix(candidate: Candidate, relative: str, path: Path) -> str:
    checks = candidate.spec.get("checks")
    if isinstance(checks, list):
        for check in checks:
            if not isinstance(check, dict) or check.get("type") != "uses_concept":
                continue
            if check.get("path") != relative:
                continue
            suffix = check.get("suffix")
            if isinstance(suffix, str) and suffix:
                return suffix if suffix.startswith(".") else f".{suffix}"
    return path.suffix


def _rename_local(text: str, suffix: str, concepts: set[str]) -> str | None:
    if suffix.lower() != ".java":
        return None
    parser = _parser(suffix)
    if parser is None or not text.strip():
        return None
    tree = parser.parse(text.encode("utf-8"))
    for name in _local_names(tree.root_node, concepts):
        new_name = name + "Renamed"
        if new_name in concepts or new_name in _KEYWORDS or not new_name.isidentifier():
            continue
        spans = _identifier_spans(tree.root_node, name)
        if not spans:
            continue
        data = text.encode("utf-8")
        for start, end in sorted(spans, reverse=True):
            data = data[:start] + new_name.encode("utf-8") + data[end:]
        return data.decode("utf-8")
    return None


def _local_names(root, concepts: set[str]) -> list[str]:
    found: list[str] = []

    def walk(node, in_function: bool) -> None:
        if node.type in _CLASS_NODES or node.type == "record_declaration":
            in_function = False
        if node.type in _SCOPE_NODES or node.type == "lambda_expression":
            in_function = True
        if node.type == "local_variable_declaration" or (in_function and node.type in _LOCAL_DECLS):
            for ident in _declared_names(node):
                if ident and ident not in concepts and ident not in _KEYWORDS:
                    found.append(ident)
        for child in node.children:
            walk(child, in_function)

    walk(root, False)
    return found


def _declared_names(node) -> list[str]:
    names: list[str] = []
    if node.type == "local_variable_declaration":
        for child in node.children:
            if child.type != "variable_declarator":
                continue
            for part in child.children:
                if part.type == "identifier":
                    names.append(_node_text(part))
                    break
        return names
    for child in node.children:
        if child.type == "identifier":
            names.append(_node_text(child))
            break
    return names


def _identifier_spans(root, name: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []

    def walk(node) -> None:
        if node.type == "identifier" and _node_text(node) == name:
            spans.append((node.start_byte, node.end_byte))
            return
        for child in node.children:
            walk(child)

    walk(root)
    return spans


def _node_text(node) -> str:
    snippet = node.text
    if not isinstance(snippet, bytes):
        return ""
    return snippet.decode("utf-8", errors="replace")


def _write_record(record: Admission, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "domain": record.domain,
        "task_id": record.task_id,
        "split": record.split,
        "source_pin": record.source_pin,
        "prompt_hash": record.prompt_hash,
        "admitted": record.admitted,
        "reasons": list(record.reasons),
        "good_status": record.good_status,
        "bad_status": record.bad_status,
        "duplicate_hits": list(record.duplicate_hits),
        "output_path": record.output_path,
    }
    path = directory / f"{record.task_id}.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
