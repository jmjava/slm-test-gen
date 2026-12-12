"""Admission gate. The same checks run for every domain pack."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from slm_test_gen.corpus import Document, duplicate_hits
from slm_test_gen.oracles import run_oracles
from slm_test_gen.pack import Candidate, Pack
from slm_test_gen.writers import write_holdout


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
