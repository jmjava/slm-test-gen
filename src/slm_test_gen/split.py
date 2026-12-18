"""Hold out one example of a concept and keep another for training.

A file is exam or training, never both. A concept is on the exam only when
one of its caller files is held out and another remains in training. Heavier
concepts are assigned first. Extra exam files are allowed only while most of
that concept's callers stay in training.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections.abc import Callable
from pathlib import Path

from slm_test_gen.clones import files_too_close, shared_ngrams
from slm_test_gen.exposure import manifest_pretraining_overlap
from slm_test_gen.oracles import judge_answer, same_text
from slm_test_gen.syntax import answer_uses, caller_span, caller_span_with_imports, parses_on_its_own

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
    corpus: Path | None = None,
) -> dict:
    chosen = concepts
    if sources is not None:
        chosen = [concept for concept in concepts if parses_on_its_own(sources, concept)]
    plan = assign_split(chosen)
    exam_concepts = [row for row in plan["concepts"] if row["on_exam"]]
    train_concepts = [row for row in plan["concepts"] if row.get("train_files")]
    return {
        "exam_files": plan["exam_files"],
        "train_files": plan["train_files"],
        "concepts": exam_concepts,
        "train_concepts": train_concepts,
        "distinct_exam_files": len(plan["exam_files"]),
        "distinct_train_files": len(plan["train_files"]),
        "usage_weights": _usage_weights(plan, max_repeat),
        "sources": str(sources) if sources is not None else "",
        "upstream_commits": source_commits(sources),
        "shared_10gram_pairs": shared_pairs(plan, sources),
        "pretraining_overlap": manifest_pretraining_overlap(plan["exam_files"], sources, corpus),
        "behavior_test": "not_configured",
    }


def render_manifest(manifest: dict) -> str:
    lines = [
        "# Frozen split",
        "",
        f"{manifest['distinct_exam_files']} exam files and {manifest['distinct_train_files']} training files.",
        "Usage weight is recorded for each training file.",
        "",
    ]
    weights = manifest.get("usage_weights") or {}
    if isinstance(weights, dict) and weights:
        lines.extend(["| Training file | Usage weight |", "| --- | --- |"])
        for name in sorted(weights):
            lines.append(f"| {name} | {weights[name]} |")
        lines.append("")
    lines.extend(
        [
            "| Score | Concept | Exam | Training |",
            "| --- | --- | --- | --- |",
        ]
    )
    for row in manifest.get("concepts") or []:
        lines.append(
            f"| {row['score']} | {row['label']} | {len(row['exam_files'])} | {len(row['train_files'])} |"
        )
    lines.append("")
    return "\n".join(lines)


_CALLER_PARAPHRASES = (
    (
        "Write a caller outside the package of {label}. "
        "The concept is defined in {where}. "
        "Return only that caller. It must use {label}."
    ),
    (
        "Write a caller outside the package of {label}, which is defined in {where}. "
        "Return only the caller you write. The caller must use {label}."
    ),
    (
        "Write a caller outside the package of {label}. "
        "Its defining file is {where}. "
        "Reply with only that caller. It has to use {label}."
    ),
    (
        "Write a caller outside the package of {label}. "
        "The defining file for the concept is {where}. "
        "Return nothing but that caller. That caller must use {label}."
    ),
    (
        "Write a caller outside the package of {label}. "
        "That concept is defined in {where}. "
        "Give back only that caller. Make it use {label}."
    ),
)


def _defined_in(source: str, source_file: str) -> str:
    return "/".join(part for part in (source, source_file) if part) or "its defining file"


def _caller_row_id(label: str, source: str, source_file: str) -> str:
    """Identify a concept by its label and defining file, not by a caller path."""
    return f"{label}\n{_defined_in(source, source_file)}"


def _fill_caller_ask(template: str, label: str, where: str) -> str:
    return template.replace("{label}", label).replace("{where}", where)


def exam_prompt(
    label: str,
    source: str = "",
    source_file: str = "",
    cloze: str = "",
    row_id: str = "",
) -> str:
    """Ask for a caller of one concept.

    The defining file keeps two concepts that share a name apart. The prompt
    does not include a caller, so more than one caller can be a right answer.
    With no row id the sentence stays fixed. A row id selects one of five
    paraphrases, and the same row id always selects the same paraphrase.
    """
    del cloze
    where = _defined_in(source, source_file)
    if row_id == "":
        return (
            f"Write a caller outside the package of {label}, defined in {where}. "
            f"Return only that caller. It must use {label}."
        )
    digest = hashlib.sha256(row_id.encode("utf-8")).digest()
    index = int.from_bytes(digest[:8], "big") % len(_CALLER_PARAPHRASES)
    return _fill_caller_ask(_CALLER_PARAPHRASES[index], label, where)


def break_token(text: str, label: str = "") -> str:
    """Change the concept name, so the file is wrong for a reason other than formatting."""
    name = label.strip()
    if name.startswith("."):
        name = name[1:]
    if name.endswith("()"):
        name = name[:-2]
    if name:
        pattern = re.compile(r"\b" + re.escape(name) + r"\b")
        broken = pattern.sub(lambda _match: name + "Broken", text)
        if broken != text and not same_text(text, broken):
            return broken
    match = _WORD.search(text)
    if match is None:
        return text + "\nbroken\n"
    word = match.group(0)
    broken = text[: match.start()] + word + "Broken" + text[match.end() :]
    if same_text(text, broken):
        return text + "\nbroken\n"
    return broken


def _use_check(label: str, suffix: str, training: list[str] | None = None) -> dict:
    check = {"type": "uses_concept", "path": "answer.txt", "label": label, "suffix": suffix or ".java"}
    if training:
        check["training"] = training
    return check


def _call_keeps(span: str, suffix: str, label: str, others: list[str]) -> bool:
    """True when the span calls the concept and renaming that concept would fail."""
    if judge_answer(span, suffix, label, others):
        return False
    return bool(judge_answer(break_token(span, label), suffix, label, others))


def _paths(manifest: dict, key: str) -> set[str]:
    found = {str(item) for item in (manifest.get(key) or []) if item}
    for name in ("concepts", "train_concepts"):
        for row in manifest.get(name) or []:
            if not isinstance(row, dict):
                continue
            found.update(str(item) for item in (row.get(key) or []) if item)
    return found


def _training_spans(files: list[str], sources: Path, label: str) -> list[str]:
    spans = []
    for rel in files:
        path = sources / rel
        if not path.is_file():
            continue
        raw = path.read_text(encoding="utf-8", errors="replace")
        span = caller_span(raw, path.suffix, label)
        if span and answer_uses(span, path.suffix, label):
            spans.append(span)
    return spans


def training_block_list(train_tasks_dir: Path, label: str) -> list[str]:
    """Every known_good written for ``label``.

    The score-time near-copy list is these texts. A source span that was not
    written is absent, and a written text stays even when ``answer_uses``
    would drop it.
    """
    spans: list[str] = []
    if not isinstance(train_tasks_dir, Path) or not train_tasks_dir.is_dir():
        return spans
    wanted = str(label).strip()
    for path in sorted(train_tasks_dir.glob("*/candidate.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        discovery = payload.get("discovery") if isinstance(payload.get("discovery"), dict) else {}
        concept = str(discovery.get("concept") or payload.get("topic") or "")
        if concept != wanted:
            continue
        good = path.parent / "known_good"
        if not good.is_dir():
            continue
        for item in sorted(file for file in good.rglob("*") if file.is_file()):
            text = item.read_text(encoding="utf-8", errors="replace")
            if text:
                spans.append(text)
    return spans


def write_exam_tasks(
    manifest: dict,
    sources: Path,
    out_dir: Path,
    *,
    domain: str = "domain",
    project_check: Callable[[dict, str], dict | None] | None = None,
    train_tasks: Path | None = None,
) -> list[Path]:
    """One exam task per concept, and one held-out caller file for that task.

    The pass rule is ``uses_concept``: the answer parses and a call names the
    concept. The held-out caller is the known-good example, not the only
    string that passes. A file already used for another concept is left out.
    A caller that is a near-copy of a written training caller is left out too.
    ``train_tasks`` supplies that block list. Without it, the list is the
    concept's source spans that pass ``answer_uses``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    used = _paths(manifest, "train_files")
    configured = 0
    index = 0
    for row in manifest.get("concepts") or []:
        if not isinstance(row, dict):
            continue
        label = str(row.get("label") or "concept")
        if train_tasks is not None:
            blocked = training_block_list(train_tasks, label)
        else:
            blocked = _training_spans(row.get("train_files") or [], sources, label)
        chosen = _first_caller(
            row.get("exam_files") or [],
            sources,
            label,
            str(row.get("source") or ""),
            str(row.get("source_file") or ""),
            used,
            blocked,
        )
        if chosen is None:
            continue
        rel, prompt, answer = chosen
        used.add(rel)
        index += 1
        task = out_dir / f"exam-{index}"
        (task / "known_good").mkdir(parents=True)
        (task / "known_bad").mkdir(parents=True)
        (task / "known_good" / "answer.txt").write_text(answer, encoding="utf-8")
        (task / "known_bad" / "answer.txt").write_text(break_token(answer, label), encoding="utf-8")
        payload = {
            "domain": domain,
            "task_id": f"exam-{index}",
            "split": "test",
            "source_pin": rel,
            "topic": label,
            "prompt": prompt,
            "spec": {"checks": [_use_check(label, Path(rel).suffix, blocked)]},
            "discovery": {
                "cited_file": rel,
                "role": "test",
                "behavior_test": "not_configured",
                "concept": label,
                "defined_in": str(row.get("source_file") or ""),
                "train_files": row.get("train_files") or [],
            },
        }
        if _apply_project_check(payload, row, rel, project_check):
            configured += 1
        (task / "candidate.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        written.append(task)
    if project_check is not None:
        manifest["behavior_test"] = "configured" if written and configured == len(written) else "not_configured"
    return written


def write_training_tasks(
    manifest: dict,
    sources: Path,
    out_dir: Path,
    *,
    domain: str = "domain",
    project_check: Callable[[dict, str], dict | None] | None = None,
) -> list[Path]:
    """One row per training caller. The prompt matches the exam. The example is that caller.

    The row stays only when its span passes the call check and renaming the
    concept in that span would fail the check. A file already used, including
    one held out for the exam, is not written again. Two written answers that
    match after whitespace is collapsed are the same item. An answer that is
    too close to an exam known-good is left out. The manifest records
    ``training_spans_seen``, ``training_rows_written``,
    ``training_near_copies_removed``, and ``training_exam_copies_removed``.
    It then records ``development_rows`` and ``development_source`` from the
    training paths already chosen, unless those fields are already set.
    Concepts that have training files and no exam file are read from
    ``train_concepts``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    used = _paths(manifest, "exam_files")
    emitted: list[str] = []
    exam_goods = _exam_known_goods(manifest, sources)
    index = 0
    spans_seen = 0
    near_removed = 0
    exam_removed = 0
    for row in _training_rows(manifest):
        label = str(row.get("label") or "concept")
        blocked = _training_spans(row.get("exam_files") or [], sources, label)
        for rel in row.get("train_files") or []:
            chosen = _first_caller(
                [rel],
                sources,
                label,
                str(row.get("source") or ""),
                str(row.get("source_file") or ""),
                used,
                blocked,
            )
            if chosen is None:
                continue
            spans_seen += 1
            chosen_rel, prompt, answer = chosen
            suffix = Path(chosen_rel).suffix
            if _same_answer(answer, emitted, suffix):
                near_removed += 1
                used.add(chosen_rel)
                continue
            if any(files_too_close(answer, good, suffix=suffix) for good in exam_goods):
                exam_removed += 1
                used.add(chosen_rel)
                continue
            used.add(chosen_rel)
            emitted.append(answer)
            index += 1
            task = out_dir / f"train-{index}"
            (task / "known_good").mkdir(parents=True)
            (task / "known_good" / "answer.txt").write_text(answer, encoding="utf-8")
            payload = {
                "domain": domain,
                "task_id": f"train-{index}",
                "split": "training",
                "source_pin": chosen_rel,
                "topic": label,
                "prompt": prompt,
                "spec": {"checks": [_use_check(label, suffix, blocked)]},
                "discovery": {
                    "cited_file": chosen_rel,
                    "role": "train",
                    "behavior_test": "not_configured",
                    "concept": label,
                    "defined_in": str(row.get("source_file") or ""),
                },
            }
            _apply_project_check(payload, row, chosen_rel, project_check)
            (task / "candidate.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            written.append(task)
    manifest["training_spans_seen"] = spans_seen
    manifest["training_rows_written"] = len(written)
    manifest["training_near_copies_removed"] = near_removed
    manifest["training_exam_copies_removed"] = exam_removed
    record_development_split(manifest)
    return written


def record_development_split(manifest: dict) -> None:
    """Record a development split from training paths. The exam is not a source.

    The training caller paths already on the manifest are sorted. Every 10th
    path is kept, counting from one, so the 10th, the 20th, and so on.
    When any training path remains and none of those positions exist, the
    first path is kept. When none remain, the subset is empty. A path that
    is also an exam file is left out. The training files stay in training.
    ``development_source`` is ``training``. A manifest that already has
    ``development_rows`` or ``development_source`` is left unchanged.
    """
    if "development_rows" in manifest or "development_source" in manifest:
        return
    exam = _paths(manifest, "exam_files")
    training = sorted(path for path in _paths(manifest, "train_files") if path not in exam)
    rows = [path for index, path in enumerate(training) if (index + 1) % 10 == 0]
    if not rows and training:
        rows = [training[0]]
    manifest["development_rows"] = rows
    manifest["development_source"] = "training"


def _first_caller(
    files: list[str],
    sources: Path,
    label: str,
    source: str,
    source_file: str,
    used: set[str],
    blocked: list[str] | None = None,
) -> tuple[str, str, str] | None:
    blocked = blocked or []
    row_id = _caller_row_id(label, source, source_file)
    for rel in files:
        if rel in used:
            continue
        path = sources / rel
        if not path.is_file():
            continue
        raw = path.read_text(encoding="utf-8", errors="replace")
        suffix = path.suffix
        span = caller_span(raw, suffix, label)
        if not span or not _call_keeps(span, suffix, label, blocked):
            continue
        prompt = exam_prompt(label, source, source_file, row_id=row_id)
        if span.strip() and span.strip() in prompt:
            continue
        if rel.replace("\\", "/") in prompt:
            continue
        answer = caller_span_with_imports(raw, suffix, label)
        if not answer or not answer.strip():
            continue
        return rel, prompt, answer
    return None


def exam_texts(manifest: dict, sources: Path) -> list[tuple[str, str]]:
    texts = []
    for rel in manifest.get("exam_files") or []:
        path = sources / rel
        if path.is_file():
            texts.append((rel, path.read_text(encoding="utf-8", errors="replace")))
    return texts


def source_commits(root: Path | None) -> list[dict]:
    """HEAD and dirty state of the checkout, or of repositories up to two levels below it.

    A repository whose HEAD cannot be read raises. Dirty is true when
    ``git status --porcelain`` is non-empty. This does not change git config.
    """
    if root is None or not root.is_dir():
        return []
    repos = [root] if (root / ".git").exists() else _repos_below(root, 2)
    rows = []
    for repo in repos:
        commit = _git_text(repo, ["rev-parse", "HEAD"])
        if not commit:
            raise RuntimeError(f"git rev-parse HEAD failed in {repo}")
        dirty = bool(_git_text(repo, ["status", "--porcelain"]))
        rel = "." if repo == root else repo.relative_to(root).as_posix()
        rows.append({"path": rel, "commit": commit, "dirty": dirty})
    return rows


def shared_pairs(plan: dict, sources: Path | None) -> list[dict]:
    """Exam and training files that share a 10-gram. The count is recorded. It is not a pass."""
    if sources is None:
        return []
    exams = [(name, _read(sources / name)) for name in plan.get("exam_files") or []]
    trains = [(name, _read(sources / name)) for name in plan.get("train_files") or []]
    pairs = []
    for exam_name, exam_text in exams:
        if not exam_text:
            continue
        for train_name, train_text in trains:
            if train_text and shared_ngrams(exam_text, train_text):
                pairs.append({"exam": exam_name, "training": train_name})
    return pairs


def _read(path: Path) -> str:
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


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


def _usage_weights(plan: dict, max_repeat: int) -> dict[str, int]:
    """Score of each training file. The number is a weight, not a row count."""
    weights = _train_weights(plan["concepts"])
    ceiling = max_repeat if max_repeat >= 1 else 1
    report: dict[str, int] = {}
    for item in plan["train_files"]:
        weight = int(weights.get(item, 1) or 1)
        if weight < 1:
            weight = 1
        report[item] = min(weight, ceiling)
    return report


def _training_rows(manifest: dict) -> list[dict]:
    if "train_concepts" in manifest:
        rows = manifest.get("train_concepts") or []
    else:
        rows = manifest.get("concepts") or []
    return [row for row in rows if isinstance(row, dict)]


def _whitespace(text: str) -> str:
    return " ".join(text.split())


def _same_answer(answer: str, prior: list[str], suffix: str) -> bool:
    folded = _whitespace(answer)
    return any(
        _whitespace(item) == folded or files_too_close(answer, item, suffix=suffix) for item in prior
    )


def _exam_known_goods(manifest: dict, sources: Path) -> list[str]:
    goods: list[str] = []
    seen: set[str] = set()
    rows: list[dict] = []
    for key in ("concepts", "train_concepts"):
        for row in manifest.get(key) or []:
            if isinstance(row, dict):
                rows.append(row)
    for row in rows:
        label = str(row.get("label") or "concept")
        source = str(row.get("source") or "")
        source_file = str(row.get("source_file") or "")
        for rel in row.get("exam_files") or []:
            if rel in seen:
                continue
            seen.add(rel)
            chosen = _first_caller([rel], sources, label, source, source_file, set(), [])
            if chosen is not None:
                goods.append(chosen[2])
    return goods


def _apply_project_check(
    payload: dict,
    row: dict,
    rel: str,
    project_check: Callable[[dict, str], dict | None] | None,
) -> bool:
    if project_check is None:
        return False
    extra = project_check(row, rel)
    if extra is None:
        payload["discovery"]["behavior_test"] = "not_configured"
        return False
    if not isinstance(extra, dict):
        raise ValueError("project_check must return a dict or None")
    payload["spec"]["checks"].append(dict(extra))
    payload["discovery"]["behavior_test"] = "configured"
    return True


def _repos_below(root: Path, depth: int) -> list[Path]:
    found: list[Path] = []

    def walk(directory: Path, level: int) -> None:
        if level >= depth:
            return
        try:
            children = sorted(path for path in directory.iterdir() if path.is_dir() and not path.is_symlink())
        except OSError:
            return
        for path in children:
            if path.name == ".git":
                continue
            if (path / ".git").exists():
                found.append(path)
                continue
            walk(path, level + 1)

    walk(root, 0)
    return found


def _git_text(repo: Path, args: list[str]) -> str:
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo), *args],
            check=False,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(f"git is not available to read {repo}") from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(f"git {' '.join(args)} failed in {repo}: {detail}")
    return completed.stdout.strip()
