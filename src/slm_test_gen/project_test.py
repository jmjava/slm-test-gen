"""Run a project's own test command.

The process exit code is the result. This module does not read the answer
for a token. A command that cannot start, and a command that times out,
are non-zero so a missing runner cannot pass.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectCommand:
    exit_code: int
    detail: str


def run_project_command(argv: list[str], *, cwd: Path, timeout: float = 60) -> ProjectCommand:
    """Run ``argv`` in ``cwd`` and return its exit code.

    ``127`` means the program was not found. ``124`` means it timed out.
    """
    if not argv or not all(isinstance(part, str) and part for part in argv):
        return ProjectCommand(2, "command argv must be a list of strings")
    if timeout <= 0:
        return ProjectCommand(2, "timeout must be positive")
    try:
        completed = subprocess.run(
            argv,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return ProjectCommand(124, "command timed out")
    except FileNotFoundError as exc:
        return ProjectCommand(127, f"command not runnable: {exc.filename}")
    if completed.returncode == 0:
        return ProjectCommand(0, "command exit 0")
    tail = (completed.stderr or completed.stdout or "").strip()[-400:]
    return ProjectCommand(completed.returncode, f"command exit {completed.returncode} {tail}".strip())


def run_project_steps(steps: list[list[str]], *, cwd: Path, timeout: float = 60) -> ProjectCommand:
    """Run each command. The first non-zero exit is the result."""
    if not steps:
        return ProjectCommand(2, "no project command")
    last = ProjectCommand(0, "command exit 0")
    for step in steps:
        last = run_project_command(step, cwd=cwd, timeout=timeout)
        if last.exit_code != 0:
            return last
    return last
