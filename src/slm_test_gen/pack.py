"""Domain packs and the candidate folders they score."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")
WRITERS = {"embabel_spec", "drivine_task", "envelope"}
SPLITS = {"test", "training"}


@dataclass(frozen=True)
class Pattern:
    id: str
    question: str
    prompt: str
    training_prompt: str
    topic: str


@dataclass(frozen=True)
class Pack:
    root: Path
    domain: str
    writer: str
    oracles: tuple[dict, ...]
    patterns: tuple[Pattern, ...]
    spec_template: dict
    lora_system: str
    raw: dict


@dataclass(frozen=True)
class Candidate:
    root: Path
    domain: str
    task_id: str
    split: str
    source_pin: str
    prompt: str
    topic: str
    spec: dict
    raw: dict


def dig(payload: object, path: str | None) -> object:
    if not path:
        return None
    current = payload
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def load_pack(path: Path) -> Pack:
    path = path.resolve()
    pack_path = path / "pack.json" if path.is_dir() else path
    raw = json.loads(pack_path.read_text(encoding="utf-8"))
    domain = raw.get("domain")
    writer = raw.get("writer")
    if not isinstance(domain, str) or not domain:
        raise ValueError(f"{pack_path} is missing domain")
    if writer not in WRITERS:
        raise ValueError(f"{pack_path} writer must be one of {sorted(WRITERS)}")
    oracles = raw.get("oracles") or []
    if not isinstance(oracles, list):
        raise ValueError(f"{pack_path} oracles must be a list")
    patterns = tuple(_pattern(item, pack_path) for item in raw.get("patterns") or [])
    lora = raw.get("lora") or {}
    system = lora.get("system") if isinstance(lora, dict) else ""
    return Pack(
        root=pack_path.parent,
        domain=domain,
        writer=writer,
        oracles=tuple(oracles),
        patterns=patterns,
        spec_template=dict(raw.get("spec_template") or {}),
        lora_system=system if isinstance(system, str) else "",
        raw=raw,
    )


def _pattern(item: object, pack_path: Path) -> Pattern:
    if not isinstance(item, dict):
        raise ValueError(f"{pack_path} pattern must be an object")
    ident = item.get("id")
    question = item.get("question")
    prompt = item.get("prompt")
    if not all(isinstance(value, str) and value for value in (ident, question, prompt)):
        raise ValueError(f"{pack_path} pattern needs id, question, and prompt")
    training = item.get("training_prompt") or ""
    topic = item.get("topic") or ident
    return Pattern(
        id=ident,
        question=question,
        prompt=prompt,
        training_prompt=training if isinstance(training, str) else "",
        topic=topic if isinstance(topic, str) else ident,
    )


def load_candidate(path: Path) -> Candidate:
    path = path.resolve()
    directory = path.parent if path.is_file() else path
    raw_path = path if path.is_file() else directory / "candidate.json"
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    domain = raw.get("domain")
    task_id = raw.get("task_id")
    prompt = raw.get("prompt")
    split = raw.get("split") or "test"
    if not isinstance(domain, str) or not domain:
        raise ValueError(f"{raw_path} is missing domain")
    if not isinstance(task_id, str) or not TASK_ID.match(task_id):
        raise ValueError(f"{raw_path} task_id must match {TASK_ID.pattern}")
    if split not in SPLITS:
        raise ValueError(f"{raw_path} split must be test or training")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"{raw_path} is missing prompt")
    spec = raw.get("spec") or {}
    if not isinstance(spec, dict):
        raise ValueError(f"{raw_path} spec must be an object")
    topic = raw.get("topic") or ""
    source_pin = raw.get("source_pin") or ""
    return Candidate(
        root=directory,
        domain=domain,
        task_id=task_id,
        split=split,
        source_pin=source_pin if isinstance(source_pin, str) else "",
        prompt=prompt,
        topic=topic if isinstance(topic, str) else "",
        spec=spec,
        raw=raw,
    )


def iter_candidates(path: Path) -> list[Path]:
    path = path.resolve()
    if (path / "candidate.json").is_file():
        return [path]
    return sorted(file.parent for file in path.rglob("candidate.json") if file.is_file())


def list_packs(directory: Path) -> list[Pack]:
    directory = directory.resolve()
    return [load_pack(file) for file in sorted(directory.glob("*/pack.json"))]
