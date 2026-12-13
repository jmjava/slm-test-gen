"""Hold out one example of a concept and keep another for training.

A file is exam or training, never both. A concept is on the exam only when
one of its caller files is held out and another remains in training. Heavier
concepts are assigned first. Extra exam files are allowed only while most of
that concept's callers stay in training.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from slm_test_gen.clones import files_too_close
from slm_test_gen.oracles import same_text
from slm_test_gen.syntax import parses_on_its_own

_WORD = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")


def assign_split(concepts: list[dict]) -> dict:
    ordered = [concept for concept in concepts if isinstance(concept, dict)]
    ordered.sort(key=lambda item: (-int(item.get("score") or 0), str(item.get("label") or "")))
    side: dict[str, str] = {}
    groups = [(concept, _files(concept)) for concept in ordered]
    for concept, files in groups:
        if len(files) < 2:
            continue
        free = [item for item in files if item not in side]
        target = _exam_target(len(files))
        already = sum(1 for item in files if side.get(item) == "exam")
        room = max(0, target - already)
        chosen: list[str] = []
        for item in free:
            if room <= 0:
                break
            if _strands(item, side, groups, chosen):
                continue
            if not _can_train_without(files, item, side, chosen):
                continue
            chosen.append(item)
            room -= 1
        for item in chosen:
            side[item] = "exam"
        for item in free:
            if item not in side:
                side[item] = "train"
    rows = []
    for concept, files in groups:
        exam = [item for item in files if side.get(item) == "exam"]
        train = [item for item in files if side.get(item) == "train"]
        rows.append(
            {
                "label": concept.get("label"),
                "source": concept.get("source"),
                "source_file": concept.get("source_file"),
                "score": int(concept.get("score") or 0),
                "exam_files": exam,
                "train_files": train,
                "on_exam": bool(exam and train),
            }
        )
    exam_files = sorted({item for item, assigned in side.items() if assigned == "exam"})
    train_files = sorted({item for item, assigned in side.items() if assigned == "train"})
    return {"exam_files": exam_files, "train_files": train_files, "concepts": rows}


def build_manifest(
    concepts: list[dict],
    *,
    sources: Path | None = None,
    max_repeat: int = 8,
) -> dict:
    chosen = concepts
    if sources is not None:
        chosen = [concept for concept in concepts if parses_on_its_own(sources, concept)]
    plan = assign_split(chosen)
    weights = _train_weights(plan["concepts"])
    copies = {item: max(1, min(weights.get(item, 1), max_repeat)) for item in plan["train_files"]}
    repeated = sum(copies.values())
    exam_concepts = [row for row in plan["concepts"] if row["on_exam"]]
    return {
        "exam_files": plan["exam_files"],
        "train_files": plan["train_files"],
        "concepts": exam_concepts,
        "distinct_exam_files": len(plan["exam_files"]),
        "distinct_train_files": len(plan["train_files"]),
        "repeated_rows": repeated,
        "file_copies": copies,
        "sources": str(sources) if sources is not None else "",
    }


def render_manifest(manifest: dict) -> str:
    lines = [
        "# Frozen split",
        "",
        f"{manifest['distinct_exam_files']} exam files and {manifest['distinct_train_files']} training files.",
        f"Repeating training files by usage weight emits {manifest['repeated_rows']} rows.",
        "",
        "| Score | Concept | Exam | Training |",
        "| --- | --- | --- | --- |",
    ]
    for row in manifest.get("concepts") or []:
        lines.append(
            f"| {row['score']} | {row['label']} | {len(row['exam_files'])} | {len(row['train_files'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def exam_prompt(label: str) -> str:
    return (
        f"Write {label} the way a caller outside its package uses it. "
        "Return only the source for that concept."
    )


def break_token(text: str) -> str:
    """Change one identifier so the file is wrong for a reason other than formatting."""
    match = _WORD.search(text)
    if match is None:
        return text + "\nbroken\n"
    word = match.group(0)
    broken = text[: match.start()] + word + "Broken" + text[match.end() :]
    if same_text(text, broken):
        return text + "\nbroken\n"
    return broken


def write_exam_tasks(manifest: dict, sources: Path, out_dir: Path, *, domain: str = "domain") -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for index, row in enumerate(manifest.get("concepts") or [], start=1):
        if not row.get("exam_files"):
            continue
        rel = row["exam_files"][0]
        source = sources / rel
        if not source.is_file():
            continue
        good = source.read_text(encoding="utf-8", errors="replace")
        prompt = exam_prompt(str(row.get("label") or "concept"))
        if good.strip() and good.strip() in prompt:
            raise ValueError(f"prompt contains the exam file for {row.get('label')}")
        task = out_dir / f"exam-{index}"
        (task / "known_good").mkdir(parents=True)
        (task / "known_bad").mkdir(parents=True)
        (task / "known_good" / "answer.txt").write_text(good, encoding="utf-8")
        (task / "known_bad" / "answer.txt").write_text(break_token(good), encoding="utf-8")
        payload = {
            "domain": domain,
            "task_id": f"exam-{index}",
            "split": "test",
            "source_pin": rel,
            "topic": str(row.get("label") or ""),
            "prompt": prompt,
            "spec": {
                "checks": [
                    {"type": "file_equals", "path": "answer.txt", "expected_content": good}
                ]
            },
            "discovery": {
                "cited_file": rel,
                "role": "test",
                "concept": row.get("label"),
                "train_files": row.get("train_files") or [],
            },
        }
        (task / "candidate.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        written.append(task)
    return written


def exam_texts(manifest: dict, sources: Path) -> list[tuple[str, str]]:
    texts = []
    for rel in manifest.get("exam_files") or []:
        path = sources / rel
        if path.is_file():
            texts.append((rel, path.read_text(encoding="utf-8", errors="replace")))
    return texts


def training_too_close(training: str, exams: list[tuple[str, str]], *, suffix: str = "") -> str:
    for name, text in exams:
        if files_too_close(training, text, suffix=suffix):
            return name
    return ""


def _files(concept: dict) -> list[str]:
    seen: list[str] = []
    for item in concept.get("used_by") or []:
        text = str(item)
        if text and text not in seen:
            seen.append(text)
    return seen


def _exam_target(count: int) -> int:
    if count <= 3:
        return 1
    return (count - 1) // 2


def _strands(file: str, side: dict[str, str], groups: list[tuple[dict, list[str]]], pending: list[str]) -> bool:
    marked = set(pending)
    marked.add(file)
    for _concept, files in groups:
        if file not in files or len(files) < 2:
            continue
        rest = [item for item in files if item not in marked and side.get(item) != "exam"]
        if not rest:
            return True
    return False


def _can_train_without(files: list[str], exam_file: str, side: dict[str, str], pending: list[str]) -> bool:
    taken = set(pending)
    taken.add(exam_file)
    return any(item not in taken and side.get(item) != "exam" for item in files)


def _train_weights(rows: list[dict]) -> dict[str, int]:
    weights: dict[str, int] = {}
    for row in rows:
        if not row.get("on_exam"):
            continue
        score = int(row.get("score") or 1)
        for item in row.get("train_files") or []:
            weights[item] = max(weights.get(item, 1), score)
    return weights
