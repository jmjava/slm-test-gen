"""A training row is a chat pair. Only the assistant answer is trainable."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.message_row import SYSTEM_CONTENT, message_row

INSTRUCTION = "Name the caller."
ANSWER = "def caller():\n    return 1\n"
BLANKS = ("", " ", "\t", "\n", " \t\n")


class MessageRowTest(unittest.TestCase):
    def test_row_is_system_user_assistant(self) -> None:
        row = message_row(INSTRUCTION, ANSWER)
        self.assertEqual(
            row,
            {
                "messages": [
                    {"role": "system", "content": "Reply with only the caller."},
                    {"role": "user", "content": INSTRUCTION},
                    {"role": "assistant", "content": ANSWER},
                ]
            },
        )
        self.assertEqual(list(row), ["messages"])
        self.assertEqual(SYSTEM_CONTENT, "Reply with only the caller.")
        self.assertIs(row["messages"][1]["content"], INSTRUCTION)
        self.assertIs(row["messages"][2]["content"], ANSWER)

    def test_answer_newlines_stay_and_only_assistant_holds_them(self) -> None:
        row = message_row(INSTRUCTION, ANSWER)
        messages = row["messages"]
        self.assertEqual([message["role"] for message in messages], ["system", "user", "assistant"])
        self.assertEqual(messages[2]["content"], ANSWER)
        self.assertIn("\n", messages[2]["content"])
        holders = [message["role"] for message in messages if message["content"] == ANSWER]
        self.assertEqual(holders, ["assistant"])
        self.assertNotIn(ANSWER, messages[0]["content"])
        self.assertNotIn(ANSWER, messages[1]["content"])

    def test_surrounding_whitespace_is_kept(self) -> None:
        instruction = "  Name the caller.  "
        answer = "  def caller():\n    return 1\n"
        row = message_row(instruction, answer)
        self.assertIs(row["messages"][1]["content"], instruction)
        self.assertIs(row["messages"][2]["content"], answer)

    def test_each_call_returns_a_fresh_row(self) -> None:
        first = message_row(INSTRUCTION, ANSWER)
        first["messages"][2]["content"] = "mutated"
        second = message_row(INSTRUCTION, ANSWER)
        self.assertEqual(second["messages"][2]["content"], ANSWER)

    def test_non_string_raises_before_a_row_is_built(self) -> None:
        rows: list[dict] = []
        cases = (
            (None, ANSWER),
            (1, ANSWER),
            (b"Name the caller.", ANSWER),
            (["Name the caller."], ANSWER),
            (True, ANSWER),
            (False, ANSWER),
            (INSTRUCTION, None),
            (INSTRUCTION, 1),
            (INSTRUCTION, b"def caller():\n    return 1\n"),
            (INSTRUCTION, ["def caller():\n    return 1\n"]),
            (INSTRUCTION, True),
            (INSTRUCTION, False),
            (None, None),
            (1, b"x"),
        )
        for instruction, answer in cases:
            with self.subTest(instruction=instruction, answer=answer):
                with self.assertRaises(ValueError) as caught:
                    rows.append(message_row(instruction, answer))
                self.assertEqual(str(caught.exception), "instruction and answer must be strings")
        self.assertEqual(rows, [])

    def test_blank_instruction_raises(self) -> None:
        rows: list[dict] = []
        for instruction in BLANKS:
            with self.subTest(instruction=instruction):
                with self.assertRaises(ValueError) as caught:
                    rows.append(message_row(instruction, ANSWER))
                self.assertEqual(str(caught.exception), "instruction is blank")
        self.assertEqual(rows, [])

    def test_blank_answer_raises(self) -> None:
        rows: list[dict] = []
        for answer in BLANKS:
            with self.subTest(answer=answer):
                with self.assertRaises(ValueError) as caught:
                    rows.append(message_row(INSTRUCTION, answer))
                self.assertEqual(str(caught.exception), "answer is blank")
        self.assertEqual(rows, [])

    def test_user_content_must_not_contain_the_answer(self) -> None:
        rows: list[dict] = []
        cases = (
            ("return the caller name", "caller"),
            (f"Implement this:\n{ANSWER}", ANSWER),
            (ANSWER, ANSWER),
            (f"prefix {ANSWER} suffix", ANSWER),
        )
        for instruction, answer in cases:
            with self.subTest(instruction=instruction):
                with self.assertRaises(ValueError) as caught:
                    rows.append(message_row(instruction, answer))
                self.assertEqual(str(caught.exception), "user content must not contain the answer")
        self.assertEqual(rows, [])

    def test_blank_is_reported_before_containment(self) -> None:
        with self.assertRaises(ValueError) as caught:
            message_row("   ", " ")
        self.assertEqual(str(caught.exception), "instruction is blank")
        with self.assertRaises(ValueError) as answer_caught:
            message_row(INSTRUCTION, " \n ")
        self.assertEqual(str(answer_caught.exception), "answer is blank")

    def test_row_is_not_written_to_a_file(self) -> None:
        source = (ROOT / "src" / "slm_test_gen" / "message_row.py").read_text(encoding="utf-8")
        self.assertNotIn("import torch", source)
        self.assertNotIn("open(", source)
        self.assertNotIn("write_text", source)
        with patch("builtins.open", side_effect=AssertionError("wrote a file")):
            row = message_row(INSTRUCTION, ANSWER)
        self.assertEqual(row["messages"][2]["content"], ANSWER)


if __name__ == "__main__":
    unittest.main()
