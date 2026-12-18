"""Write LoRA rows from the training split only."""

from __future__ import annotations

import json
from pathlib import Path

from slm_test_gen.clones import files_too_close
from slm_test_gen.corpus import Document, duplicate_hits
from slm_test_gen.gate import answer_leaks
from slm_test_gen.oracles import run_oracles
from slm_test_gen.pack import Candidate, Pack, iter_candidates, load_candidate
from slm_test_gen.usage import weight_for


def export_lora(
    pack: Pack,
    candidates_dir: Path,
    holdout: list[Document],
    out_path: Path,
    *,
    formats: tuple[str, ...],
    threshold: float,
    allow_empty_holdout: bool,
    usage: dict | None = None,
    max_repeat: int = 1,
    exam_texts: list[tuple[str, str]] | None = None,
) -> dict:
    written: list[dict] = []
    rejected: list[dict] = []
    card_rows: list[dict] = []
    instruct_rows: list[dict] = []
    message_rows: list[dict] = []
    seen_ids: set[str] = set()

    for directory in iter_candidates(candidates_dir):
        candidate = load_candidate(directory)
        reasons = _reasons(
            pack,
            candidate,
            holdout,
            threshold,
            allow_empty_holdout,
            exam_texts or [],
        )
        if reasons:
            rejected.append({"task_id": candidate.task_id, "reasons": reasons})
            continue
        completion = _completion(candidate.root / "known_good")
        row_id = _unique_id(candidate.task_id, seen_ids)
        topic = candidate.topic or candidate.domain
        weight, copies = _copies(candidate, usage, max_repeat)
        if "instruct" in formats:
            row = {
                "id": row_id,
                "topic": topic,
                "instruction": candidate.prompt,
                "response": completion,
            }
            if usage is not None:
                row["weight"] = weight
            instruct_rows.extend(dict(row) for _copy in range(copies))
        if "messages" in formats:
            messages = []
            if pack.lora_system:
                messages.append({"role": "system", "content": pack.lora_system})
            messages.append({"role": "user", "content": candidate.prompt})
            messages.append({"role": "assistant", "content": completion})
            row = {
                "id": row_id,
                "topic": topic,
                "domain": candidate.domain,
                "source_pin": candidate.source_pin,
                "messages": messages,
            }
            if usage is not None:
                row["weight"] = weight
            message_rows.extend(dict(row) for _copy in range(copies))
        card_rows.append(
            {
                "instruction": candidate.prompt,
                "response": completion,
                "domain": candidate.domain,
            }
        )
        written.append(
            {
                "id": row_id,
                "task_id": candidate.task_id,
                "source_pin": candidate.source_pin,
                "weight": weight,
                "copies": copies,
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}
    if "instruct" in formats:
        target = out_path if out_path.suffix == ".jsonl" and "messages" not in formats else _sibling(out_path, ".jsonl")
        if "messages" in formats and out_path.suffix == ".jsonl":
            target = out_path
        _write_jsonl(target, instruct_rows)
        outputs["instruct"] = str(target)
    if "messages" in formats:
        if formats == ("messages",) and out_path.suffix == ".jsonl":
            target = out_path
        else:
            target = _sibling(out_path, ".messages.jsonl")
        _write_jsonl(target, message_rows)
        outputs["messages"] = str(target)
    report = {
        "domain": pack.domain,
        "formats": list(formats),
        "outputs": outputs,
        "written": written,
        "rejected": rejected,
        "holdout_check": "empty_allowed" if allow_empty_holdout and not holdout else "compared",
    }
    sidecar = _sibling(out_path, ".written.json")
    listed: dict[str, list[dict]] = {}
    if "instruct" in formats:
        listed["instruct"] = instruct_rows
    if "messages" in formats:
        listed["messages"] = message_rows
    sidecar.write_text(json.dumps(listed, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report["sidecar"] = str(sidecar)
    card_path = _sibling(out_path, ".card.md")
    card_path.write_text(render_lora_card(card_rows, rejected), encoding="utf-8")
    report["card"] = str(card_path)
    report_path = _sibling(out_path, ".report.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["report"] = str(report_path)
    return report


def _copies(candidate: Candidate, usage: dict | None, max_repeat: int) -> tuple[int, int]:
    """Return the recorded weight and one copy. Identical rows are not repeated."""
    if max_repeat < 1:
        raise ValueError("--max-repeat must be positive")
    if usage is None:
        return 1, 1
    discovery = candidate.raw.get("discovery") if isinstance(candidate.raw, dict) else None
    cited = ""
    if isinstance(discovery, dict):
        cited = str(discovery.get("cited_file") or "")
    return weight_for(usage, cited), 1


def _reasons(
    pack: Pack,
    candidate: Candidate,
    holdout: list[Document],
    threshold: float,
    allow_empty_holdout: bool,
    exam_texts: list[tuple[str, str]] | None = None,
) -> list[str]:
    reasons: list[str] = []
    if candidate.domain != pack.domain:
        reasons.append(f"domain is {candidate.domain}; pack is {pack.domain}")
    if candidate.split != "training":
        reasons.append("split is test; LoRA export takes the training split")
    if not holdout and not allow_empty_holdout:
        reasons.append("holdout set is empty")
    hits = duplicate_hits(candidate.prompt, holdout, threshold) if holdout else []
    if hits:
        reasons.append("near-duplicate of a holdout prompt")
    good = candidate.root / "known_good"
    for path in sorted(item for item in good.rglob("*") if item.is_file()) if good.is_dir() else []:
        body = path.read_text(encoding="utf-8", errors="replace")
        for name, exam in exam_texts or []:
            if files_too_close(body, exam, suffix=path.suffix.lower()):
                reasons.append(f"near-copy of an exam file {name}")
                break
    if not good.is_dir() or not any(path.is_file() for path in good.rglob("*")):
        reasons.append("known_good has no files")
        return reasons
    reasons.extend(answer_leaks(candidate))
    outcome = run_oracles(pack, candidate, good)
    if outcome.status == "fail":
        reasons.append(f"known_good failed: {outcome.detail}")
    elif outcome.status == "error":
        reasons.append(f"known_good error: {outcome.detail}")
    elif outcome.status != "pass":
        reasons.append(f"known_good {outcome.status}: {outcome.detail}")
    return reasons


def _completion(answer_dir: Path) -> str:
    files = sorted(path for path in answer_dir.rglob("*") if path.is_file())
    if len(files) == 1:
        return files[0].read_text(encoding="utf-8", errors="replace")
    parts = []
    for path in files:
        rel = path.relative_to(answer_dir).as_posix()
        body = path.read_text(encoding="utf-8", errors="replace").rstrip()
        parts.append(f"```{rel}\n{body}\n```")
    return "\n\n".join(parts)


def _unique_id(task_id: str, seen: set[str]) -> str:
    if task_id not in seen:
        seen.add(task_id)
        return task_id
    number = 2
    while f"{task_id}-{number}" in seen:
        number += 1
    ident = f"{task_id}-{number}"
    seen.add(ident)
    return ident


def _sibling(path: Path, suffix: str) -> Path:
    name = path.name
    if name.endswith(".jsonl"):
        name = name[: -len(".jsonl")]
    return path.with_name(name + suffix)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8")


def render_lora_card(written: list[dict], rejected: list[dict]) -> str:
    """Markdown card for one LoRA export."""
    lines = [
        "# LoRA data card",
        "",
        _row_count("Written", len(written)),
        _row_count("Rejected", len(rejected)),
    ]
    domains: dict[str, int] = {}
    for row in written:
        domain = row.get("domain")
        if isinstance(domain, str) and domain:
            domains[domain] = domains.get(domain, 0) + 1
    if domains:
        lines.extend(["", "## Domains", ""])
        for name in sorted(domains):
            lines.append(f"- {name}: {domains[name]}")
    if written:
        lengths = [_response_length(row) for row in written]
        lines.extend(
            [
                "",
                "## Length",
                "",
                f"Shortest response: {min(lengths)} characters.",
                f"Longest response: {max(lengths)} characters.",
            ]
        )
    for index, row in enumerate(written[:5], start=1):
        instruction = row.get("instruction")
        response = row.get("response")
        lines.extend(
            [
                "",
                f"### Sample {index}",
                "",
                "Input",
                "",
                _fence(instruction if isinstance(instruction, str) else ""),
                "",
                "Expected output",
                "",
                _fence(response if isinstance(response, str) else ""),
            ]
        )
    return "\n".join(lines) + "\n"


def _row_count(label: str, count: int) -> str:
    noun = "row" if count == 1 else "rows"
    return f"{label}: {count} {noun}."


def _response_length(row: dict) -> int:
    response = row.get("response")
    if isinstance(response, str):
        return len(response)
    return 0


def _fence(text: str) -> str:
    ticks = 3
    while "`" * ticks in text:
        ticks += 1
    bar = "`" * ticks
    return f"{bar}\n{text}\n{bar}"
