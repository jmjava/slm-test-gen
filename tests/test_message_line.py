"""Append one chat training row as a JSON line."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.message_line import write_message_line
from slm_test_gen.message_row import message_row

INSTRUCTION = "Name the caller."
ANSWER = "def caller():\n    return 1\n"
OTHER_INSTRUCTION = "Name the other caller."
OTHER_ANSWER = "def other():\n    return 2\n"


class MessageLineTest(unittest.TestCase):
    def test_two_calls_append_two_json_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            write_message_line(path, INSTRUCTION, ANSWER)
            write_message_line(path, OTHER_INSTRUCTION, OTHER_ANSWER)
            text = path.read_text(encoding="utf-8")
            lines = text.splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(text.count("\n"), 2)
            first = json.loads(lines[0])
            second = json.loads(lines[1])
            self.assertEqual(first, message_row(INSTRUCTION, ANSWER))
            self.assertEqual(second, message_row(OTHER_INSTRUCTION, OTHER_ANSWER))
            self.assertEqual(first["messages"][2]["role"], "assistant")
            self.assertEqual(second["messages"][2]["role"], "assistant")
            self.assertEqual(first["messages"][2]["content"], ANSWER)
            self.assertEqual(second["messages"][2]["content"], OTHER_ANSWER)

    def test_non_path_raises_before_open(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw = str(Path(tmp) / "rows.jsonl")
            cases = (raw, None, 1, b"rows.jsonl")
            for path in cases:
                with self.subTest(path=path):
                    with self.assertRaises(ValueError):
                        write_message_line(path, INSTRUCTION, ANSWER)
            self.assertFalse(Path(raw).exists())

    def test_usage_train_name_raises_before_open(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "usage-train.jsonl"
            nested = Path(tmp) / "nested" / "usage-train.jsonl"
            with patch("builtins.open", side_effect=AssertionError("opened")):
                with self.assertRaises(ValueError):
                    write_message_line(path, INSTRUCTION, ANSWER)
                with self.assertRaises(ValueError):
                    write_message_line(nested, INSTRUCTION, ANSWER)
            self.assertFalse(path.exists())
            self.assertFalse(nested.exists())
            self.assertFalse(nested.parent.exists())

    def test_casefolded_usage_train_name_raises_before_open(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            names = ("Usage-Train.JSONL", "USAGE-TRAIN.jsonl", "usage-Train.Jsonl")
            with patch("builtins.open", side_effect=AssertionError("opened")):
                for name in names:
                    path = Path(tmp) / name
                    nested = Path(tmp) / "nested" / name
                    with self.subTest(name=name):
                        with self.assertRaises(ValueError):
                            write_message_line(path, INSTRUCTION, ANSWER)
                        with self.assertRaises(ValueError):
                            write_message_line(nested, INSTRUCTION, ANSWER)
                    self.assertFalse(path.exists())
                    self.assertFalse(nested.exists())
                    self.assertFalse(nested.parent.exists())

    def test_forbidden_path_part_raises_before_open(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = (
                root / "has\nnewline.jsonl",
                root / "has\rcarriage.jsonl",
                root / "has\x00nul.jsonl",
                root / "dir\nname" / "rows.jsonl",
                root / "dir\rname" / "rows.jsonl",
                root / "dir\x00name" / "rows.jsonl",
            )
            with patch("builtins.open", side_effect=AssertionError("opened")):
                for path in cases:
                    with self.subTest(path=path):
                        with self.assertRaises(ValueError):
                            write_message_line(path, INSTRUCTION, ANSWER)
            self.assertFalse((root / "has\nnewline.jsonl").exists())
            self.assertFalse((root / "has\rcarriage.jsonl").exists())
            self.assertFalse((root / "dir\nname").exists())
            self.assertFalse((root / "dir\rname").exists())

    def test_symlink_raises_before_open(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "rows.jsonl"
            link = root / "link.jsonl"
            broken = root / "broken.jsonl"
            target.write_text("kept\n", encoding="utf-8")
            link.symlink_to(target)
            broken.symlink_to(root / "missing.jsonl")
            with patch("builtins.open", side_effect=AssertionError("opened")):
                with self.assertRaises(ValueError):
                    write_message_line(link, INSTRUCTION, ANSWER)
                with self.assertRaises(ValueError):
                    write_message_line(broken, INSTRUCTION, ANSWER)
            self.assertEqual(target.read_text(encoding="utf-8"), "kept\n")
            self.assertTrue(link.is_symlink())
            self.assertTrue(broken.is_symlink())

    def test_module_does_not_import_torch(self) -> None:
        source = (ROOT / "src" / "slm_test_gen" / "message_line.py").read_text(encoding="utf-8")
        self.assertNotIn("import torch", source)
        self.assertIn("from slm_test_gen.message_row import message_row", source)


if __name__ == "__main__":
    unittest.main()
