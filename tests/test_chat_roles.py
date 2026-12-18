"""Require system, user, then assistant."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.chat_roles import require_roles

SYSTEM = "Reply with only the caller."
USER = "Name the caller."
ASSISTANT = "def caller():\n    return 1\n"
BLANKS = ("", " ", "\t", "\n", " \t\n")


def _row(system: str = SYSTEM, user: str = USER, assistant: str = ASSISTANT) -> dict:
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }


class ChatRolesTest(unittest.TestCase):
    def test_returns_the_same_system_user_assistant_row(self) -> None:
        row = _row()
        row["completion"] = "ignored"
        self.assertIs(require_roles(row), row)
        self.assertEqual(
            [message["role"] for message in row["messages"]],
            ["system", "user", "assistant"],
        )
        self.assertEqual(row["completion"], "ignored")
        self.assertIs(row["messages"][0]["content"], SYSTEM)
        self.assertIs(row["messages"][1]["content"], USER)
        self.assertIs(row["messages"][2]["content"], ASSISTANT)

    def test_completion_field_is_not_checked(self) -> None:
        row = _row()
        row["completion"] = 1
        self.assertIs(require_roles(row), row)
        self.assertEqual(row["completion"], 1)
        with self.assertRaises(ValueError) as caught:
            require_roles({"completion": "code"})
        self.assertNotIn("completion", str(caught.exception))

    def test_assistant_only_row_raises(self) -> None:
        with self.assertRaises(ValueError):
            require_roles({"messages": [{"role": "assistant", "content": "code"}]})

    def test_missing_messages_list_raises(self) -> None:
        cases = (
            {},
            {"messages": None},
            {"messages": "system user assistant"},
            {"messages": {"role": "system", "content": SYSTEM}},
            {"id": "chat-1"},
        )
        for row in cases:
            with self.subTest(row=row):
                with self.assertRaises(ValueError) as caught:
                    require_roles(row)
                self.assertEqual(str(caught.exception), "chat row requires a messages list")

    def test_wrong_role_raises(self) -> None:
        cases = (
            ("user", "system", "assistant"),
            ("assistant", "user", "system"),
            ("system", "assistant", "user"),
            ("System", "user", "assistant"),
            ("system", "user", "Assistant"),
        )
        for roles in cases:
            with self.subTest(roles=roles):
                row = _row()
                for message, role in zip(row["messages"], roles):
                    message["role"] = role
                with self.assertRaises(ValueError) as caught:
                    require_roles(row)
                self.assertEqual(
                    str(caught.exception),
                    "roles must be system, user, and assistant",
                )

    def test_missing_role_raises(self) -> None:
        row = _row()
        del row["messages"][1]["role"]
        with self.assertRaises(ValueError) as caught:
            require_roles(row)
        self.assertEqual(str(caught.exception), "roles must be system, user, and assistant")

    def test_non_string_content_raises(self) -> None:
        bad = (None, 1, b"code", ["code"], True, False, {"text": "code"})
        for index in range(3):
            for content in bad:
                with self.subTest(index=index, content=content):
                    row = _row()
                    row["messages"][index]["content"] = content
                    with self.assertRaises(ValueError) as caught:
                        require_roles(row)
                    self.assertEqual(str(caught.exception), "content must be a string")

    def test_missing_content_raises(self) -> None:
        row = _row()
        del row["messages"][2]["content"]
        with self.assertRaises(ValueError) as caught:
            require_roles(row)
        self.assertEqual(str(caught.exception), "content must be a string")

    def test_blank_content_raises(self) -> None:
        for index in range(3):
            for content in BLANKS:
                with self.subTest(index=index, content=content):
                    contents = [SYSTEM, USER, ASSISTANT]
                    contents[index] = content
                    with self.assertRaises(ValueError) as caught:
                        require_roles(_row(*contents))
                    self.assertEqual(str(caught.exception), "content is blank")

    def test_surrounding_whitespace_is_kept(self) -> None:
        row = _row("  system  ", "\nuser\n", "  def caller():\n    return 1\n")
        self.assertIs(require_roles(row), row)
        self.assertEqual(row["messages"][0]["content"], "  system  ")
        self.assertEqual(row["messages"][2]["content"], "  def caller():\n    return 1\n")

    def test_wrong_length_raises(self) -> None:
        valid = _row()["messages"]
        cases = (
            [],
            valid[:1],
            valid[:2],
            valid + [{"role": "assistant", "content": "extra"}],
        )
        for messages in cases:
            with self.subTest(count=len(messages)):
                with self.assertRaises(ValueError) as caught:
                    require_roles({"messages": messages})
                self.assertEqual(
                    str(caught.exception),
                    "messages must be system, user, and assistant",
                )

    def test_non_dict_message_raises(self) -> None:
        for index in range(3):
            for message in ("system", None, ["role", "system"], 1):
                with self.subTest(index=index, message=message):
                    row = _row()
                    row["messages"][index] = message
                    with self.assertRaises(ValueError) as caught:
                        require_roles(row)
                    self.assertEqual(str(caught.exception), "each message must be a dict")

    def test_non_dict_row_raises(self) -> None:
        for row in (None, [], "messages", 1, b"{}"):
            with self.subTest(row=row):
                with self.assertRaises(ValueError) as caught:
                    require_roles(row)
                self.assertEqual(str(caught.exception), "row must be a dict")

    def test_module_does_not_import_torch_or_open_a_file(self) -> None:
        source = (ROOT / "src" / "slm_test_gen" / "chat_roles.py").read_text(encoding="utf-8")
        self.assertNotIn("import torch", source)
        self.assertNotIn("open(", source)
        with patch("builtins.open", side_effect=AssertionError("opened a file")):
            row = require_roles(_row())
        self.assertEqual(row["messages"][2]["content"], ASSISTANT)


if __name__ == "__main__":
    unittest.main()
