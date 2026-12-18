"""Write one training candidate for each accepted caller hit.

A hit is accepted when it carries a string path and the caller source, and
the path is outside the library repository. Each candidate is a directory
with candidate.json and known_good/answer.txt. This module does not write
usage-train.jsonl and does not admit, score, or train a row.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from slm_test_gen.spider.search import Runner, search_callers
from slm_test_gen.spider.terms import has_forbidden, import_terms, require_search_term


def collect_candidates(
    library: object,
    language: object,
    repository: object,
    instruction: object,
    runner: Runner,
    out_dir: Path,
    *,
    domain: str | None = None,
) -> list[Path]:
    """Search through runner and write one training candidate per accepted hit."""
    for term in import_terms(library, language):
        require_search_term(term)
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instruction must be a string")
    if domain is not None and (not isinstance(domain, str) or not domain.strip()):
        raise ValueError("domain must be a string")
    excluded = repository.strip() if isinstance(repository, str) else ""
    found = search_callers(library, language, repository, runner)
    accepted = [hit for hit in found if _accepted(hit, excluded)]
    chosen = domain.strip() if isinstance(domain, str) else _domain(library)
    return write_candidates(
        accepted,
        out_dir=out_dir,
        instruction=instruction,
        domain=chosen,
    )


def write_candidates(
    hits: Iterable[object],
    *,
    out_dir: Path,
    instruction: str,
    domain: str,
) -> list[Path]:
    """Write candidate directories for hits that already carry path and source."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for hit in hits:
        parsed = _parse(hit)
        if parsed is None:
            continue
        path, source, _repo = parsed
        task_id = f"caller-{len(written) + 1}"
        dest = root / task_id
        (dest / "known_good").mkdir(parents=True, exist_ok=True)
        (dest / "known_good" / "answer.txt").write_text(source, encoding="utf-8")
        payload = {
            "domain": domain,
            "task_id": task_id,
            "split": "training",
            "instruction": instruction,
            "prompt": instruction,
            "source_pin": path,
            "spec": {},
        }
        (dest / "candidate.json").write_text(
            json.dumps(payload, indent=2) + "\n",
            encoding="utf-8",
        )
        written.append(dest)
    return written


def _domain(library: object) -> str:
    if isinstance(library, str) and library.strip():
        return library.strip()
    return "usage"


def _accepted(hit: object, library_repo: str) -> bool:
    parsed = _parse(hit)
    if parsed is None:
        return False
    path, _source, repo = parsed
    if repo == library_repo:
        return False
    if path == library_repo or path.startswith(library_repo + "/"):
        return False
    return True


def _parse(hit: object) -> tuple[str, str, str | None] | None:
    path = _get(hit, "path")
    source = _get(hit, "source")
    if not isinstance(path, str) or not isinstance(source, str) or not path:
        return None
    if has_forbidden(path):
        return None
    return path, source, _hit_repository(hit)


def _hit_repository(hit: object) -> str | None:
    repo = _get(hit, "repository")
    if isinstance(repo, str):
        return repo
    if isinstance(repo, dict):
        full = repo.get("full_name")
        if isinstance(full, str):
            return full
    return None


def _get(hit: object, name: str) -> object:
    if isinstance(hit, dict):
        return hit.get(name)
    return getattr(hit, name, None)
