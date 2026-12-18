"""Oracle runners. A pack lists the checks a domain already trusts."""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from slm_test_gen.clones import files_too_close
from slm_test_gen.pack import Candidate, Pack, dig
from slm_test_gen.syntax import answer_uses


@dataclass(frozen=True)
class OracleOutcome:
    status: str
    detail: str


def run_oracles(pack: Pack, candidate: Candidate, answer_dir: Path) -> OracleOutcome:
    applied = 0
    for index, oracle in enumerate(pack.oracles, start=1):
        outcome = _one(oracle, candidate, answer_dir)
        if outcome.status == "skip":
            continue
        applied += 1
        if outcome.status != "pass":
            return OracleOutcome(outcome.status, f"oracle {index}: {outcome.detail}")
    if applied == 0:
        return OracleOutcome("skipped", "no oracle ran")
    return OracleOutcome("pass", f"{applied} oracle(s) passed")


def _one(oracle: dict, candidate: Candidate, answer_dir: Path) -> OracleOutcome:
    kind = oracle.get("type")
    when = oracle.get("when")
    if isinstance(when, str) and not dig(candidate.raw, when):
        return OracleOutcome("skip", "when is false")
    if kind == "regex_files":
        return _regex(oracle, candidate, answer_dir)
    if kind == "file_equals":
        return _files(oracle, candidate, answer_dir)
    if kind == "command":
        return _command(oracle, candidate, answer_dir)
    return OracleOutcome("error", f"unknown oracle type {kind}")


def _regex(oracle: dict, candidate: Candidate, answer_dir: Path) -> OracleOutcome:
    checks = dig(candidate.raw, oracle.get("checks"))
    if not isinstance(checks, list) or not checks:
        return OracleOutcome("skip", "no regex checks")
    pattern = oracle.get("glob") or "**/*"
    files = [path for path in sorted(answer_dir.glob(pattern)) if path.is_file()]
    if not files:
        return OracleOutcome("fail", "no files matched the oracle glob")
    text = "\n".join(path.read_text(encoding="utf-8", errors="replace") for path in files)
    for check in checks:
        if not isinstance(check, dict) or check.get("kind", "regex") != "regex":
            return OracleOutcome("error", "structure check is not a regex")
        try:
            matched = re.search(check.get("pattern") or "", text) is not None
        except re.error as exc:
            return OracleOutcome("error", f"invalid regex: {exc}")
        if not matched:
            return OracleOutcome("fail", str(check.get("message") or "regex missed"))
    return OracleOutcome("pass", "regex checks matched")


def _files(oracle: dict, candidate: Candidate, answer_dir: Path) -> OracleOutcome:
    checks = dig(candidate.raw, oracle.get("checks"))
    if not isinstance(checks, list) or not checks:
        return OracleOutcome("skip", "no file checks")
    for check in checks:
        if not isinstance(check, dict):
            return OracleOutcome("error", "file check is not an object")
        rel = check.get("path")
        if not isinstance(rel, str) or not rel:
            return OracleOutcome("error", "file check is missing path")
        target = answer_dir / rel
        if not target.is_file():
            return OracleOutcome("fail", f"missing {rel}")
        kind = check.get("type")
        actual = target.read_text(encoding="utf-8", errors="replace")
        if kind == "file_equals":
            expected = check.get("expected_content")
            if not isinstance(expected, str) or not same_text(actual, expected):
                return OracleOutcome("fail", f"{rel} does not equal expected_content")
        elif kind == "uses_concept":
            label = check.get("label")
            suffix = str(check.get("suffix") or Path(rel).suffix)
            training = check.get("training") if isinstance(check.get("training"), list) else []
            if not isinstance(label, str):
                return OracleOutcome("fail", f"{rel} does not call {label}")
            reason = judge_answer(actual, suffix, label, [str(item) for item in training if isinstance(item, str)])
            if reason:
                return OracleOutcome("fail", f"{rel} {reason}")
        elif kind == "project_test":
            argv = check.get("argv")
            if not isinstance(argv, list) or not argv:
                return OracleOutcome("fail", f"{rel} has no project test")
            outcome = _command(
                {"argv": [str(part) for part in argv], "timeout_seconds": check.get("timeout_seconds")},
                candidate,
                answer_dir,
            )
            if outcome.status != "pass":
                return outcome
        elif kind == "file_sha256":
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            if digest != check.get("expected_sha256"):
                return OracleOutcome("fail", f"{rel} sha256 differs")
        else:
            return OracleOutcome("error", f"unknown file check {kind}")
    return OracleOutcome("pass", "file checks matched")


def judge_answer(source: str, suffix: str, label: str, training: list[str] | None = None) -> str:
    """Empty when the answer may pass. A reason when it must fail.

    A fenced answer is judged on the first code block. A call through a typed
    variable passes. A near-copy of a training caller fails even when that
    call is present. This is the checker the lab runs.
    """
    from slm_test_gen.judge import extract_answer

    source = extract_answer(source)
    if not answer_uses(source, suffix, label):
        return f"does not call {label}"
    for item in training or []:
        if item and files_too_close(source, item, suffix=suffix):
            return "near-copy of a training caller"
    return ""


def same_text(actual: str, expected: str) -> bool:
    """True when the texts differ only by formatting.

    Newlines, indentation, blank lines, and trailing spaces are formatting.
    A changed token is a different answer. Both sides are normalized, so a
    raw literal and a stripped return can still match.
    """
    return _formatted(actual) == _formatted(expected)


def _formatted(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line)


def _command(oracle: dict, candidate: Candidate, answer_dir: Path) -> OracleOutcome:
    argv = oracle.get("argv")
    if not argv:
        argv = dig(candidate.raw, oracle.get("argv_field"))
    if not argv:
        return OracleOutcome("skip", "no command argv")
    if not isinstance(argv, list) or not all(isinstance(part, str) and part for part in argv):
        return OracleOutcome("error", "command argv must be a list of strings")
    timeout = oracle.get("timeout_seconds")
    if timeout is None:
        timeout = dig(candidate.raw, oracle.get("timeout_field"))
    if not isinstance(timeout, (int, float)) or timeout <= 0:
        timeout = 30
    work = Path(tempfile.mkdtemp(prefix="slm-test-gen-"))
    try:
        _stage(oracle, candidate.root, answer_dir, work)
        expanded = _expand(argv, candidate.root, answer_dir, work)
        try:
            completed = subprocess.run(
                expanded,
                cwd=work,
                capture_output=True,
                text=True,
                timeout=float(timeout),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return OracleOutcome("error", "command timed out")
        except FileNotFoundError as exc:
            return OracleOutcome("error", f"command not runnable: {exc.filename}")
        if completed.returncode == 0:
            return OracleOutcome("pass", "command exit 0")
        tail = (completed.stderr or completed.stdout or "").strip()[-400:]
        return OracleOutcome("fail", f"command exit {completed.returncode} {tail}".strip())
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _stage(oracle: dict, candidate_root: Path, answer_dir: Path, work: Path) -> None:
    for item in oracle.get("include") or []:
        source = candidate_root / str(item)
        if source.is_file():
            shutil.copy(source, work / source.name)
        elif source.is_dir():
            shutil.copytree(source, work / source.name)
    for path in sorted(item for item in answer_dir.rglob("*") if item.is_file()):
        dest = work / path.relative_to(answer_dir)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, dest)


def _expand(argv: list[str], candidate_root: Path, answer_dir: Path, work: Path) -> list[str]:
    answer_files = [str(path) for path in sorted(answer_dir.rglob("*")) if path.is_file()]
    expanded: list[str] = []
    for arg in argv:
        if arg == "{answer_files}":
            expanded.extend(answer_files)
            continue
        expanded.append(
            arg.replace("{answer_dir}", str(answer_dir))
            .replace("{task_dir}", str(candidate_root))
            .replace("{work}", str(work))
        )
    return expanded
