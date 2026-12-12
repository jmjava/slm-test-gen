"""Admission oracle for the sum-counts example. Recomputes the fixture sum."""

import json
import sys
from pathlib import Path


def main() -> int:
    data = json.loads(Path("fixture/data.json").read_text(encoding="utf-8"))
    expected = str(sum(data["counts"])) + "\n"
    got = Path("answer.txt").read_text(encoding="utf-8")
    return 0 if got == expected else 1


if __name__ == "__main__":
    sys.exit(main())
