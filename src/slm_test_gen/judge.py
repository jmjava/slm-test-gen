"""One pass rule for admission and for the lab.

Read one JSON object from stdin with string fields ``source``, ``suffix``,
and ``label``, and a ``training`` list of strings. All four fields are
required. A missing field or a field of the wrong type is a checker error.

Stdout is always one JSON line:

- exit 0: ``{"verdict":"pass"}``
- exit 1: ``{"verdict":"fail","reason":"..."}``
- exit 2: ``{"verdict":"error","reason":"..."}``

Exit 2 is a checker error. That includes invalid JSON, a payload that is not
an object, and bad or missing fields. The traceback goes to stderr. A
rejection of the answer is exit 1, not exit 2.
"""

from __future__ import annotations

import json
import re
import sys
import traceback

_FENCE = re.compile(r"```[^\n`]*\r?\n(.*?)```", re.DOTALL)


def extract_answer(text: str) -> str:
    """First fenced block when the text has one, otherwise the raw text.

    Surrounding whitespace is removed. Admission and the lab both use this,
    so a model that wraps its answer in ```lang ... ``` is judged on the
    code inside the first fence.
    """
    if not isinstance(text, str):
        return ""
    match = _FENCE.search(text)
    body = match.group(1) if match else text
    return body.strip()


def main() -> int:
    try:
        return _judge_stdin()
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        reason = str(exc).strip() or exc.__class__.__name__
        _emit({"verdict": "error", "reason": reason})
        return 2


def _judge_stdin() -> int:
    from slm_test_gen.oracles import judge_answer

    payload = json.loads(sys.stdin.read())
    if not isinstance(payload, dict):
        return _error("judge payload must be an object")
    missing = [key for key in ("source", "suffix", "label", "training") if key not in payload]
    if missing:
        return _error("judge payload requires source, suffix, label, and training")
    source = payload.get("source")
    suffix = payload.get("suffix")
    label = payload.get("label")
    training = payload.get("training")
    if not isinstance(source, str) or not isinstance(suffix, str) or not isinstance(label, str):
        return _error("judge payload requires source, suffix, and label strings")
    if not _string_list(training):
        return _error("judge payload field training must be a list of strings")
    reason = judge_answer(source, suffix, label, training)
    if reason:
        _emit({"verdict": "fail", "reason": reason})
        return 1
    _emit({"verdict": "pass"})
    return 0


def _string_list(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _error(reason: str) -> int:
    _emit({"verdict": "error", "reason": reason})
    return 2


def _emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
