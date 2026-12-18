"""Build a training payload whose source pin is the commit sha."""

from __future__ import annotations

from slm_test_gen.spider.hit_pin import hit_pin


def pin_payload(hit: object, instruction: object) -> dict[str, str]:
    """Return a training payload for one search hit.

    ``source_pin`` is the sha from ``hit_pin``. ``source_path`` is the path.
    ``split`` is the string training. ``instruction`` and ``prompt`` are the
    instruction. A blank instruction raises ValueError before ``hit_pin`` is
    called. Nothing is written.
    """
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instruction must be a non-empty string")
    pinned = hit_pin(hit)
    return {
        "source_pin": pinned["sha"],
        "source_path": pinned["path"],
        "split": "training",
        "instruction": instruction,
        "prompt": instruction,
    }
