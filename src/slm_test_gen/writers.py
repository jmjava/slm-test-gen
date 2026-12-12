"""Holdout writers. Each one emits the JSON shape that domain's scorer already reads."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from slm_test_gen.pack import Candidate

DRIVINE_AREAS = {"generation", "repair", "query", "graph_rag", "integration"}


def write_holdout(writer: str, candidate: Candidate, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    if writer == "embabel_spec":
        return _embabel(candidate, out_dir)
    if writer == "drivine_task":
        return _drivine(candidate, out_dir)
    if writer == "envelope":
        return _envelope(candidate, out_dir)
    raise ValueError(f"unknown writer {writer}")


def _embabel(candidate: Candidate, out_dir: Path) -> Path:
    spec = candidate.spec
    checks = spec.get("checks")
    structure = spec.get("structure_checks")
    if not isinstance(checks, dict) or not isinstance(structure, list):
        raise ValueError("embabel spec needs checks and structure_checks")
    payload = {
        "task_id": candidate.task_id,
        "prompt_id": spec.get("prompt_id") or f"{candidate.domain}-{candidate.task_id.lower()}-v1",
        "prompt": candidate.prompt,
        "checks": checks,
        "input_project": spec.get("input_project") if isinstance(spec.get("input_project"), dict) else {},
        "structure_checks": structure,
        "prose_checks": spec.get("prose_checks") if isinstance(spec.get("prose_checks"), list) else [],
        "requires_extraction": bool(spec.get("requires_extraction", True)),
    }
    return _dump(out_dir / f"{candidate.task_id}.json", payload)


def _drivine(candidate: Candidate, out_dir: Path) -> Path:
    spec = candidate.spec
    area = spec.get("area")
    if spec.get("task_spec_version") != "1":
        raise ValueError("drivine spec task_spec_version must be \"1\"")
    if area not in DRIVINE_AREAS:
        raise ValueError(f"drivine spec area must be one of {sorted(DRIVINE_AREAS)}")
    for key in (
        "answer_language",
        "expected_output_files",
        "fixture_dir",
        "oracle_argv",
        "timeout_seconds",
        "pins",
        "checks",
    ):
        if key not in spec:
            raise ValueError(f"drivine spec is missing {key}")
    pins = spec["pins"]
    if not isinstance(pins, dict) or not pins.get("source") or not pins.get("package"):
        raise ValueError("drivine spec pins need source and package")
    payload = {
        "task_spec_version": "1",
        "task_id": candidate.task_id,
        "domain": "drivine",
        "area": area,
        "prompt": candidate.prompt,
        "answer_language": spec["answer_language"],
        "expected_output_files": spec["expected_output_files"],
        "fixture_dir": spec["fixture_dir"],
        "oracle_argv": spec["oracle_argv"],
        "timeout_seconds": spec["timeout_seconds"],
        "pins": {"source": pins["source"], "package": pins["package"]},
        "checks": spec["checks"],
    }
    task_dir = out_dir / candidate.task_id
    if task_dir.exists():
        shutil.rmtree(task_dir)
    task_dir.mkdir(parents=True)
    _publish_support(candidate, task_dir)
    return _dump(task_dir / "task.json", payload)


def _publish_support(candidate: Candidate, task_dir: Path) -> None:
    fixture = candidate.root / "fixture"
    if fixture.is_dir():
        shutil.copytree(fixture, task_dir / "fixture")
    argv = candidate.spec.get("oracle_argv") or []
    if isinstance(argv, list):
        for arg in argv:
            source = candidate.root / str(arg)
            if source.is_file():
                shutil.copy(source, task_dir / source.name)


def _envelope(candidate: Candidate, out_dir: Path) -> Path:
    payload = {
        "domain": candidate.domain,
        "task_id": candidate.task_id,
        "split": candidate.split,
        "source_pin": candidate.source_pin,
        "prompt": candidate.prompt,
        "spec": candidate.spec,
    }
    return _dump(out_dir / f"{candidate.task_id}.json", payload)


def _dump(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
