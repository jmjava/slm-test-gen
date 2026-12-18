"""Chat rows are required. The response-only training format is retired."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.response_only import require_chat_row


class ResponseOnlyTest(unittest.TestCase):
    def test_messages_list_is_returned_unchanged(self) -> None:
        messages = [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "ping"},
            {"role": "assistant", "content": "pong"},
        ]
        row = {"id": "chat-1", "messages": messages, "completion": "ignored"}
        result = require_chat_row(row)
        self.assertIs(result, row)
        self.assertIs(result["messages"], messages)
        self.assertEqual(result["completion"], "ignored")

    def test_empty_messages_list_is_a_chat_row(self) -> None:
        row = {"messages": []}
        self.assertIs(require_chat_row(row), row)

    def test_roles_inside_messages_are_not_checked(self) -> None:
        messages = [
            {"role": "tool", "content": 5},
            {"nope": True},
            "not-a-message",
        ]
        row = {"messages": messages}
        result = require_chat_row(row)
        self.assertIs(result, row)
        self.assertEqual(result["messages"], messages)

    def test_non_dict_raises(self) -> None:
        for row in (None, "text", ["messages"], 1, 1.5, True, False, b"{}"):
            with self.subTest(row=row):
                with self.assertRaises(ValueError) as caught:
                    require_chat_row(row)
                self.assertNotIn("response-only", str(caught.exception))

    def test_lone_completion_response_or_text_is_rejected(self) -> None:
        rows = (
            {"completion": "the answer"},
            {"response": "the answer"},
            {"text": "the answer"},
            {"completion": "the answer", "id": 7},
            {"response": "", "score": 0.2},
            {"text": None},
        )
        for row in rows:
            with self.subTest(row=row):
                with self.assertRaises(ValueError) as caught:
                    require_chat_row(row)
                self.assertIn("response-only", str(caught.exception))

    def test_other_rows_without_messages_still_fail(self) -> None:
        rows = (
            {},
            {"instruction": "do this", "response": "did it"},
            {"prompt": "ask", "completion": "reply"},
            {"id": "abc", "response": "hi"},
            {"messages": "not-a-list"},
            {"messages": None},
        )
        for row in rows:
            with self.subTest(row=row):
                with self.assertRaises(ValueError) as caught:
                    require_chat_row(row)
                self.assertNotIn("response-only", str(caught.exception))

    def test_messages_that_are_not_a_list_with_lone_text_are_response_only(self) -> None:
        row = {"messages": None, "text": "orphan"}
        with self.assertRaises(ValueError) as caught:
            require_chat_row(row)
        self.assertIn("response-only", str(caught.exception))
