"""Search query log lines. Successful writes use a temporary file."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from slm_test_gen.search_log import record_query


class SearchLogTest(unittest.TestCase):
    def test_two_records_are_two_json_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "search.jsonl"
            record_query(path, "kiln", 1, "2026-12-17T18:00:00Z")
            record_query(path, "spider", 2, "2026-12-17T18:01:00Z")
            text = path.read_text(encoding="utf-8")
            lines = text.splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(text.count("\n"), 2)
            self.assertEqual(
                json.loads(lines[0]),
                {"query": "kiln", "page": 1, "at": "2026-12-17T18:00:00Z"},
            )
            self.assertEqual(
                json.loads(lines[1]),
                {"query": "spider", "page": 2, "at": "2026-12-17T18:01:00Z"},
            )

    def test_bad_field_raises_before_open(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "absent" / "search.jsonl"
            cases = (
                ("", 1, "t"),
                ("bad\nquery", 1, "t"),
                ("bad\rquery", 1, "t"),
                ("bad\0query", 1, "t"),
                (1, 1, "t"),
                ("q", True, "t"),
                ("q", False, "t"),
                ("q", 0, "t"),
                ("q", -1, "t"),
                ("q", 1.5, "t"),
                ("q", 1, ""),
                ("q", 1, None),
            )
            for query, page, at in cases:
                with self.subTest(query=query, page=page, at=at):
                    with self.assertRaises(ValueError):
                        record_query(missing, query, page, at)
                    self.assertFalse(missing.parent.exists())
                    self.assertFalse(missing.exists())
