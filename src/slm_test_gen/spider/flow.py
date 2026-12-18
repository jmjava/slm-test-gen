"""One training candidate, after every spider gate.

Search stays in ``search.py``. This module does not call GitHub. A hit is
kept only when the repository, license, commit pin, dependency version,
secret scan, parsed call, and caller span all pass. The written
``source_pin`` is the commit sha.
"""

from __future__ import annotations

from pathlib import Path

from slm_test_gen.build_range import build_in_range
from slm_test_gen.candidate_write import write_candidate
from slm_test_gen.licensed_row import licensed_row
from slm_test_gen.repo_exclude import reject_search_hit
from slm_test_gen.spider.admit_source import admit_source
from slm_test_gen.spider.payload import pin_payload
from slm_test_gen.syntax import caller_span_with_imports


def admit_candidate(
    hit: object,
    *,
    concept: str,
    instruction: str,
    license_payload: object,
    build_text: str,
    library: str,
    spec: str,
    fork: bool,
    mirror_url: str,
    suffix: str,
    root: Path,
    name: str,
) -> Path:
    """Write one training candidate or raise before any file is created."""
    if not isinstance(hit, dict):
        raise ValueError("hit must be a dict")
    repository = hit.get("repository")
    if not isinstance(repository, str):
        raise ValueError("repository must be a string")
    reject_search_hit(repository, fork, mirror_url)
    payload = pin_payload(hit, instruction)
    payload = licensed_row(payload, license_payload)
    version = build_in_range(build_text, library, spec)
    source = hit.get("source")
    if not isinstance(source, str):
        raise ValueError("source must be a string")
    admit_source(source, concept)
    span = caller_span_with_imports(source, suffix, concept)
    if span is None:
        raise ValueError("caller span is missing")
    payload["version"] = version
    payload["concept"] = concept
    write_candidate(root, name, payload, span)
    return root / name
