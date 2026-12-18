"""A version is returned only when it is exact and inside the spec."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.ranged_pin import in_range


class RangedPinTest(unittest.TestCase):
    def test_exact_pin_returns_the_same_version(self) -> None:
        self.assertEqual(in_range("1.2.3", "1.2.3"), "1.2.3")

    def test_half_open_range_returns_an_interior_version(self) -> None:
        self.assertEqual(in_range("1.2.3", "[1.2,1.3)"), "1.2.3")

    def test_caret_against_range_raises(self) -> None:
        with self.assertRaises(ValueError):
            in_range("^1.2.3", "[1.2,1.3)")

    def test_exclusive_upper_bound_raises(self) -> None:
        with self.assertRaises(ValueError):
            in_range("1.3.0", "[1.2,1.3)")

    def test_caret_exact_pin_raises(self) -> None:
        with self.assertRaises(ValueError):
            in_range("^1.2.3", "1.2.3")

    def test_version_below_range_raises(self) -> None:
        with self.assertRaises(ValueError):
            in_range("1.1.9", "[1.2,1.3)")

    def test_non_string_version_raises(self) -> None:
        for value in (None, 1, True, b"1.2.3"):
            with self.assertRaises(ValueError):
                in_range(value, "[1.2,1.3)")
