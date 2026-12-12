"""Classify Graphify citations into test stubs and training candidates."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

from slm_test_gen.corpus import SKIP_DIRS
from slm_test_gen.pack import Pack

MAX_HASH_BYTES = 1_000_000


def discover(
    pack: Pack,
    source_root: Path,
    train_root: Path,
    client,
    out_dir: Path,
    *,
    budget: int,
    depth: int,
    graphify_label: str,
) -> dict:
    source_root = source_root.resolve()
    train_root = train_root.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    train_hashes = _hash_tree(train_root)
    test_rows: list[dict] = []
    training_rows: list[dict] = []
    pattern_rows: list[dict] = []
    used: set[str] = set()
    seen_training: set[str] = set()

    for pattern in pack.patterns:
        source_hit = client.query(source_root, pattern.question, budget, depth)
        train_hit = client.query(train_root, pattern.question, budget, depth)
        source_files, source_dropped = cited_existing(source_root, source_hit)
        train_files, train_dropped = cited_existing(train_root, train_hit)
        pattern_rows.append(
            {
                "id": pattern.id,
                "question": pattern.question,
                "source_matched": source_hit.matched,
                "train_matched": train_hit.matched,
                "source_cited": source_files,
                "train_cited": train_files,
                "dropped": source_dropped + train_dropped,
            }
        )
        overlapped: set[str] = set()
        for rel in source_files:
            digest = _file_sha(source_root / rel)
            train_match = train_hashes.get(digest)
            if train_match is None:
                task_id = _unique(f"{_slug(pattern.id)}-{_slug(Path(rel).stem)}", used)
                _write_test(pack, pattern, source_root, rel, out_dir / "test" / task_id, task_id)
                test_rows.append(
                    {"task_id": task_id, "cited_file": rel, "reason": "source_only", "path": f"test/{task_id}"}
                )
                continue
            overlapped.add(digest)
            if digest in seen_training:
                continue
            seen_training.add(digest)
            if not pattern.training_prompt:
                training_rows.append(
                    {
                        "task_id": "",
                        "cited_file": train_match,
                        "reason": "pattern has no training_prompt",
                        "overlap": rel,
                    }
                )
                continue
            task_id = _unique(f"{_slug(pattern.id)}-{_slug(Path(train_match).stem)}", used)
            _write_training(
                pack,
                pattern,
                train_root,
                train_match,
                out_dir / "training" / task_id,
                task_id,
                reason="content_overlap",
                overlap=rel,
            )
            training_rows.append(
                {
                    "task_id": task_id,
                    "cited_file": train_match,
                    "reason": "content_overlap",
                    "overlap": rel,
                    "path": f"training/{task_id}",
                }
            )
        for rel in train_files:
            digest = _file_sha(train_root / rel)
            if digest in seen_training or digest in overlapped:
                seen_training.add(digest)
                continue
            seen_training.add(digest)
            if not pattern.training_prompt:
                training_rows.append(
                    {"task_id": "", "cited_file": rel, "reason": "pattern has no training_prompt"}
                )
                continue
            task_id = _unique(f"{_slug(pattern.id)}-{_slug(Path(rel).stem)}", used)
            _write_training(
                pack,
                pattern,
                train_root,
                rel,
                out_dir / "training" / task_id,
                task_id,
                reason="cited_in_training",
                overlap="",
            )
            training_rows.append(
                {
                    "task_id": task_id,
                    "cited_file": rel,
                    "reason": "cited_in_training",
                    "path": f"training/{task_id}",
                }
            )

    report = {
        "domain": pack.domain,
        "source_root": str(source_root),
        "train_root": str(train_root),
        "graphify": graphify_label,
        "patterns": pattern_rows,
        "test": test_rows,
        "training": training_rows,
    }
    if source_root == train_root:
        report["note"] = "source_root and train_root are the same directory; cited files stay on the training side"
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def cited_existing(root: Path, hit) -> tuple[list[str], list[str]]:
    from slm_test_gen.graphify import cited_files

    return cited_files(root, hit)


def _write_test(pack: Pack, pattern, root: Path, rel: str, dest: Path, task_id: str) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    evidence = dest / "evidence"
    evidence.mkdir(parents=True)
    _copy_inside(root, rel, evidence)
    _candidate(
        dest,
        pack=pack,
        task_id=task_id,
        split="test",
        prompt=pattern.prompt,
        topic=pattern.topic,
        source_pin=f"graphify:{pattern.id}:{rel}",
        discovery={"pattern": pattern.id, "cited_file": rel, "role": "test", "reason": "source_only"},
    )


def _write_training(
    pack: Pack,
    pattern,
    root: Path,
    rel: str,
    dest: Path,
    task_id: str,
    *,
    reason: str,
    overlap: str,
) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    (dest / "known_good").mkdir(parents=True)
    _copy_inside(root, rel, dest / "known_good")
    prompt = pattern.training_prompt.replace("{path}", rel)
    _candidate(
        dest,
        pack=pack,
        task_id=task_id,
        split="training",
        prompt=prompt,
        topic=pattern.topic,
        source_pin=f"graphify:{pattern.id}:{rel}",
        discovery={
            "pattern": pattern.id,
            "cited_file": rel,
            "role": "training",
            "reason": reason,
            "overlap": overlap,
        },
    )


def _candidate(
    dest: Path,
    *,
    pack: Pack,
    task_id: str,
    split: str,
    prompt: str,
    topic: str,
    source_pin: str,
    discovery: dict,
) -> None:
    payload = {
        "domain": pack.domain,
        "task_id": task_id,
        "split": split,
        "source_pin": source_pin,
        "topic": topic,
        "prompt": prompt,
        "spec": pack.spec_template,
        "discovery": discovery,
    }
    (dest / "candidate.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _copy_inside(root: Path, rel: str, dest_dir: Path) -> None:
    source = (root / rel).resolve()
    source.relative_to(root.resolve())
    target = dest_dir / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(source, target)


def _hash_tree(root: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    if not root.is_dir():
        return hashes
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        nested = path.relative_to(root).parts[:-1]
        if any(part in SKIP_DIRS for part in nested):
            continue
        if path.stat().st_size > MAX_HASH_BYTES:
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        hashes.setdefault(digest, path.relative_to(root).as_posix())
    return hashes


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-.")
    return (cleaned[:48] or "item")


def _unique(base: str, used: set[str]) -> str:
    if base not in used:
        used.add(base)
        return base
    number = 2
    while f"{base}-{number}" in used:
        number += 1
    ident = f"{base}-{number}"
    used.add(ident)
    return ident
