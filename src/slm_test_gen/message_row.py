"""A training row is a chat pair. Only the assistant answer is trainable."""

from __future__ import annotations

SYSTEM_CONTENT = "Reply with only the caller."


def message_row(instruction: str, answer: str) -> dict:
    """Return a system, user, assistant chat row.

    The user content is the instruction. The assistant content is the answer
    and is the only trainable text. The user content must not contain the
    answer. A non-string raises ValueError. A blank instruction or a blank
    answer raises ValueError. The answer may contain newlines. Nothing is
    written to a file.
    """
    if not isinstance(instruction, str) or not isinstance(answer, str):
        raise ValueError("instruction and answer must be strings")
    if instruction.strip() == "":
        raise ValueError("instruction is blank")
    if answer.strip() == "":
        raise ValueError("answer is blank")
    if answer in instruction:
        raise ValueError("user content must not contain the answer")
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_CONTENT},
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": answer},
        ]
    }
