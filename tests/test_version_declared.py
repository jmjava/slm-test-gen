"""A version is returned only when it is one exact declared version."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.version_declared import require_declared


class VersionDeclaredTest(unittest.TestCase):
    def test_exact_version_is_returned_unchanged(self) -> None:
        for version in ("1.2.3", "1", "10.20.30", "01.02.03"):
            self.assertEqual(require_declared(version), version)

    def test_non_string_raises(self) -> None:
        for value in (None, 1, True, b"1.2.3"):
            with self.assertRaises(ValueError):
                require_declared(value)

    def test_empty_string_raises(self) -> None:
        with self.assertRaises(ValueError):
            require_declared("")

    def test_caret_tilde_and_star_raise(self) -> None:
        for version in ("^1.2.3", "~1.2.3", "1.2.*"):
            with self.assertRaises(ValueError):
                require_declared(version)

    def test_comma_space_newline_carriage_return_and_nul_raise(self) -> None:
        for version in ("1.2.3,1.4.0", "1.2.3 ", "1.2.3\n", "1.2.3\r", "1.2.3\0"):
            with self.assertRaises(ValueError):
                require_declared(version)

    def test_other_characters_raise(self) -> None:
        for version in ("1.2.3-SNAPSHOT", ">=1.2.3", "v1.2.3"):
            with self.assertRaises(ValueError):
                require_declared(version)
