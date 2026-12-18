"""Name the files that belong to one training candidate."""

from __future__ import annotations

from pathlib import Path

from slm_test_gen.candidate_path import candidate_dir


def candidate_files(root: Path, name: str) -> tuple[Path, Path]:
    """Return ``candidate.json`` and ``known_good/answer.txt`` for one candidate.

    The candidate directory comes from ``candidate_dir``. An unsafe name
    raises ValueError before either path is built. This function does not
    write a file.
    """
    directory = candidate_dir(root, name)
    return (directory / "candidate.json", directory / "known_good" / "answer.txt")
