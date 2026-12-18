"""A version is returned only when it matches an exact pin or a Maven range."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.version_range import accept_version


class VersionRangeTest(unittest.TestCase):
    def test_exact_pin_returns_the_same_version(self) -> None:
        self.assertEqual(accept_version("1.2.3", "1.2.3"), "1.2.3")
        with self.assertRaises(ValueError):
            accept_version("1.2.4", "1.2.3")

    def test_half_open_range_accepts_the_interior(self) -> None:
        spec = "[1.2,1.3)"
        self.assertEqual(accept_version("1.2.0", spec), "1.2.0")
        self.assertEqual(accept_version("1.2.9", spec), "1.2.9")
        self.assertEqual(accept_version("1.2", spec), "1.2")
        for version in ("1.3.0", "1.1.9", "1.3"):
            with self.assertRaises(ValueError):
                accept_version(version, spec)

    def test_range_compares_components_as_integers(self) -> None:
        self.assertEqual(accept_version("1.10", "[1.9,1.11)"), "1.10")
        self.assertEqual(accept_version("1.02", "[1.2,1.3)"), "1.02")
        for version in ("not-a-version", "abc"):
            with self.assertRaises(ValueError):
                accept_version(version, "[1.2,1.3)")

    def test_non_string_raises(self) -> None:
        for value in (None, 1, True, b"1.2.3"):
            with self.assertRaises(ValueError):
                accept_version(value, "1.2.3")
            with self.assertRaises(ValueError):
                accept_version("1.2.3", value)

    def test_newline_carriage_return_and_nul_raise(self) -> None:
        for dirty in ("1.2.3\n", "1.2.3\r", "1.2.3\0", "\n1.2.3"):
            with self.assertRaises(ValueError):
                accept_version(dirty, "1.2.3")
            with self.assertRaises(ValueError):
                accept_version("1.2.3", dirty)
            with self.assertRaises(ValueError):
                accept_version(dirty, "[1.2,1.3)")

    def test_range_must_be_closed_on_the_left_and_open_on_the_right(self) -> None:
        for spec in ("(1.2,1.3)", "[1.2,1.3]", "(1.2,1.3]", "[1.2,1.3]"):
            with self.assertRaises(ValueError):
                accept_version("1.2.0", spec)

    def test_range_bounds_must_be_two_dotted_numeric_versions(self) -> None:
        for spec in (
            "[1.2,abc)",
            "[abc,1.3)",
            "[1.2.3-SNAPSHOT,1.3)",
            "[1.2,1.3,1.4)",
            "[1.2,)",
            "[,1.3)",
            "[1.2,1.3 )",
        ):
            with self.assertRaises(ValueError):
                accept_version("1.2.0", spec)
