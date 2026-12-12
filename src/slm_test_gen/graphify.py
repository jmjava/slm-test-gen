"""Graphify query adapter.

The CLI and the pinned Python client both return cited source files.
Discovery classifies those files. This module does not score them.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class QueryHit:
    query_text: str
    source_files: tuple[str, ...]
    matched: bool


def commands(
    mode: str,
    *,
    root: Path,
    question: str,
    budget: int,
    depth: int,
    binary: str = "graphify",
) -> list[list[str]]:
    if mode == "python":
        module = [sys.executable, "-m", "slm_test_gen.graphify_client"]
        return [
            [*module, "index", "--root", str(root)],
            [
                *module,
                "query",
                "--root",
                str(root),
                "--question",
                question,
                "--budget",
                str(budget),
                "--depth",
                str(depth),
            ],
        ]
    if mode == "cli":
        return [
            [binary, "extract", str(root), "--code-only"],
            [binary, "query", question, "--budget", str(budget), "--depth", str(depth)],
        ]
    raise ValueError("graphify client must be cli or python")


class SubprocessGraphClient:
    def __init__(self, mode: str, binary: str = "graphify") -> None:
        if mode not in {"cli", "python"}:
            raise ValueError("graphify client must be cli or python")
        self.mode = mode
        self.binary = binary
        self._indexed: set[Path] = set()

    def query(self, root: Path, question: str, budget: int, depth: int) -> QueryHit:
        root = root.resolve()
        planned = commands(
            self.mode,
            root=root,
            question=question,
            budget=budget,
            depth=depth,
            binary=self.binary,
        )
        if root not in self._indexed:
            _run(planned[0], cwd=None if self.mode == "python" else root)
            self._indexed.add(root)
        completed = _run(planned[1], cwd=root if self.mode == "cli" else None)
        return parse_hit(completed.stdout)


class FixtureGraphClient:
    """Replays a recorded citation list. Tests and offline runs use this."""

    def __init__(self, source_root: Path, train_root: Path, payload: dict) -> None:
        self.source_root = source_root.resolve()
        self.train_root = train_root.resolve()
        self.payload = payload

    def query(self, root: Path, question: str, budget: int, depth: int) -> QueryHit:
        del budget, depth
        root = root.resolve()
        if root == self.source_root:
            side = "source"
        elif root == self.train_root:
            side = "train"
        else:
            raise ValueError(f"fixture has no side for {root}")
        for item in self.payload.get(side) or []:
            if item.get("question") == question:
                files = tuple(str(path) for path in item.get("source_files") or [])
                return QueryHit(
                    query_text=str(item.get("query_text") or ""),
                    source_files=files,
                    matched=bool(item.get("matched", True)),
                )
        return QueryHit(query_text="", source_files=(), matched=False)


def parse_hit(stdout: str) -> QueryHit:
    payload = None
    for line in stdout.splitlines():
        if line.startswith("{"):
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                payload = None
    if isinstance(payload, dict):
        files = tuple(str(item) for item in payload.get("source_files") or [])
        return QueryHit(
            query_text=str(payload.get("query_text") or ""),
            source_files=files,
            matched=bool(payload.get("matched", True)),
        )
    return QueryHit(query_text=stdout, source_files=(), matched=bool(stdout.strip()))


def cited_files(root: Path, hit: QueryHit) -> tuple[list[str], list[str]]:
    """Return existing relative paths and the citations that were dropped."""
    root = root.resolve()
    found: list[str] = []
    dropped: list[str] = []
    seen: set[str] = set()
    raw_names = list(hit.source_files)
    raw_names.extend(_paths_in_text(hit.query_text))
    for raw in raw_names:
        rel = _relative(root, raw)
        if rel is None:
            dropped.append(raw)
            continue
        if rel not in seen:
            seen.add(rel)
            found.append(rel)
    return found, dropped


def _relative(root: Path, raw: str) -> str | None:
    text = raw.replace("\\", "/").strip()
    if not text or text.startswith("..") or "/../" in f"/{text}/":
        return None
    path = Path(text)
    if path.is_absolute():
        try:
            rel = path.resolve().relative_to(root).as_posix()
        except ValueError:
            return None
    else:
        rel = text.lstrip("./")
    if rel.startswith("..") or "/../" in f"/{rel}/":
        return None
    if (root / rel).is_file():
        return rel
    return None


def _paths_in_text(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9_./\\-]+\.[A-Za-z0-9]+", text)


def _run(argv: list[str], cwd: Path | None) -> subprocess.CompletedProcess[str]:
    try:
        completed = subprocess.run(
            argv,
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(f"graphify command is not runnable: {argv[0]}") from exc
    if completed.returncode != 0:
        tail = (completed.stderr or completed.stdout or "").strip()[-500:]
        raise RuntimeError(f"{argv[0]} exit {completed.returncode}: {tail}")
    return completed
