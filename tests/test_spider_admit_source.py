"""A scanned caller is admitted only when it imports and calls the concept."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.spider.admit_source import admit_source

PRIVATE_KEY_BODY = "NOTAREALKEYBODY"
JAVA = "import com.example.Client; client.run()"


class SpiderAdmitSourceTest(unittest.TestCase):
    def test_java_import_and_call_returns_client(self) -> None:
        concept = "Client"
        self.assertIs(admit_source(JAVA, concept), concept)

    def test_private_key_line_names_the_kind_only(self) -> None:
        text = (
            "-----BEGIN PRIVATE KEY-----\n"
            f"{PRIVATE_KEY_BODY}\n"
            "-----END PRIVATE KEY-----\n"
        )
        with self.assertRaises(ValueError) as caught:
            admit_source(text, "Client")
        self.assertEqual(str(caught.exception), "private_key")
        self.assertNotIn(PRIVATE_KEY_BODY, str(caught.exception))
        self.assertNotIn("BEGIN", str(caught.exception))

    def test_import_without_call_raises(self) -> None:
        with self.assertRaises(ValueError):
            admit_source("import com.example.Client;", "Client")

    def test_call_without_import_raises(self) -> None:
        with self.assertRaises(ValueError):
            admit_source("client.run()", "Client")

    def test_admit_does_not_write_a_file(self) -> None:
        source = (ROOT / "src" / "slm_test_gen" / "spider" / "admit_source.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("open(", source)
        self.assertNotIn("write_text", source)
        self.assertIn("from slm_test_gen.spider.screen import screen_caller", source)
        self.assertIn("from slm_test_gen.parse_confirm import confirm_usage", source)
        self.assertIn("screen_caller(", source)
        self.assertIn("confirm_usage(", source)
        with patch("builtins.open", side_effect=AssertionError("wrote a file")):
            concept = "Client"
            self.assertIs(admit_source(JAVA, concept), concept)
            with self.assertRaises(ValueError):
                admit_source("import com.example.Client;", concept)


if __name__ == "__main__":
    unittest.main()
