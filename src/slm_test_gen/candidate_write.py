"""Write one screened training candidate.

``write_candidate`` calls ``screen_caller`` before it creates either file.
It writes the two paths from ``candidate_files`` and does not write
usage-train.jsonl.
"""

from __future__ import annotations

import json
from pathlib import Path

from slm_test_gen.candidate_layout import candidate_files
from slm_test_gen.spider.screen import screen_caller


def write_candidate(root: Path, name: str, payload: object, source: str) -> None:
    """Write ``candidate.json`` and ``known_good/answer.txt`` for one candidate.

    ``payload`` must be a dict and is written as ``candidate.json``.
    ``source`` is screened and then written as ``known_good/answer.txt``.
    ``screen_caller`` runs before either file is created. An unsafe name
    raises ValueError and writes nothing. A private-key line raises
    ValueError and leaves no directory behind.
    """
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict")
    candidate_json, answer_txt = candidate_files(root, name)
    screened = screen_caller(source)
    rendered = json.dumps(payload, indent=2) + "\n"
    candidate_json.parent.mkdir(parents=True, exist_ok=True)
    answer_txt.parent.mkdir(parents=True, exist_ok=True)
    candidate_json.write_text(rendered, encoding="utf-8")
    answer_txt.write_text(screened, encoding="utf-8")
