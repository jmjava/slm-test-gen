"""A caller is scanned before it is saved."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.spider.screen import screen_caller

PRIVATE_KEY_BODY = "NOTAREALKEYBODY"
CLIENT = """\
def build():
    client = Client("localhost")
    return client
"""


class SpiderScreenTest(unittest.TestCase):
    def test_empty_scan_returns_the_source(self) -> None:
        source = "client = Client('localhost')\n"
        with patch("slm_test_gen.spider.screen.scan_secrets", return_value=[]) as scanned:
            self.assertIs(screen_caller(source), source)
        scanned.assert_called_once_with(source)

    def test_private_key_line_names_the_kind_only(self) -> None:
        text = (
            "-----BEGIN PRIVATE KEY-----\n"
            f"{PRIVATE_KEY_BODY}\n"
            "-----END PRIVATE KEY-----\n"
        )
        with self.assertRaises(ValueError) as caught:
            screen_caller(text)
        self.assertEqual(str(caught.exception), "private_key")
        self.assertNotIn(PRIVATE_KEY_BODY, str(caught.exception))
        self.assertNotIn("BEGIN", str(caught.exception))

    def test_client_constructor_is_returned_unchanged(self) -> None:
        self.assertIs(screen_caller(CLIENT), CLIENT)

    def test_screen_does_not_write_a_file(self) -> None:
        source = (ROOT / "src" / "slm_test_gen" / "spider" / "screen.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("open(", source)
        self.assertNotIn("write_text", source)
        with patch("builtins.open", side_effect=AssertionError("wrote a file")):
            self.assertIs(screen_caller(CLIENT), CLIENT)


if __name__ == "__main__":
    unittest.main()
