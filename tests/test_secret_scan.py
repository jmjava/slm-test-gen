"""Caller source is rejected when it contains a secret marker."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.secret_scan import scan_secrets

PRIVATE_KEY_BODY = "MIIEfakeprivatekeybody"
AWS_KEY = "AKIAABCDEFGHIJKLMNOP"
LONG_PASSWORD = "012345678901"
SHORT_PASSWORD = "01234567890"
LONG_SECRET = "abcdefghijkl"
LONG_API_KEY = "mnopqrstuvwx"
CLIENT = """\
def build():
    client = Client("localhost")
    return client.run()
"""


class SecretScanTest(unittest.TestCase):
    def test_non_string_raises_before_a_marker_is_read(self) -> None:
        for value in (None, 1, b"-----BEGIN PRIVATE KEY-----", ["password"], True):
            with self.subTest(value=value):
                with self.assertRaises(ValueError) as caught:
                    scan_secrets(value)
                self.assertEqual(str(caught.exception), "text must be a string")
                self.assertNotIn(PRIVATE_KEY_BODY, str(caught.exception))

    def test_private_key_line_names_the_kind_only(self) -> None:
        text = f"-----BEGIN PRIVATE KEY-----\n{PRIVATE_KEY_BODY}\n-----END PRIVATE KEY-----\n"
        with self.assertRaises(ValueError) as caught:
            scan_secrets(text)
        self.assertEqual(str(caught.exception), "private_key")
        self.assertNotIn(PRIVATE_KEY_BODY, str(caught.exception))

    def test_aws_prefix_names_the_kind_only(self) -> None:
        text = f'client = Client(token="{AWS_KEY}")\n'
        with self.assertRaises(ValueError) as caught:
            scan_secrets(text)
        self.assertEqual(str(caught.exception), "aws_access_key")
        self.assertNotIn(AWS_KEY, str(caught.exception))

    def test_short_aws_prefix_is_not_a_secret(self) -> None:
        self.assertEqual(scan_secrets('token = "AKIAABCDEFGHIJKLMNO"\n'), [])

    def test_long_password_assignment_names_the_kind_only(self) -> None:
        with self.assertRaises(ValueError) as caught:
            scan_secrets(f'password = "{LONG_PASSWORD}"\n')
        self.assertEqual(str(caught.exception), "password")
        self.assertNotIn(LONG_PASSWORD, str(caught.exception))

    def test_short_quoted_password_is_not_a_secret(self) -> None:
        self.assertEqual(scan_secrets(f'password = "{SHORT_PASSWORD}"\n'), [])

    def test_secret_and_api_key_assignments_name_the_kind_only(self) -> None:
        with self.assertRaises(ValueError) as caught:
            scan_secrets(f"secret = '{LONG_SECRET}'\n")
        self.assertEqual(str(caught.exception), "secret")
        self.assertNotIn(LONG_SECRET, str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            scan_secrets(f'api_key = "{LONG_API_KEY}"\n')
        self.assertEqual(str(caught.exception), "api_key")
        self.assertNotIn(LONG_API_KEY, str(caught.exception))

    def test_unquoted_and_longer_name_are_not_secrets(self) -> None:
        self.assertEqual(scan_secrets("password = abcdefghijkl\n"), [])
        self.assertEqual(scan_secrets(f'my_password = "{LONG_PASSWORD}extra"\n'), [])

    def test_client_constructor_returns_an_empty_list(self) -> None:
        self.assertEqual(scan_secrets(CLIENT), [])

    def test_empty_text_returns_an_empty_list(self) -> None:
        self.assertEqual(scan_secrets(""), [])
