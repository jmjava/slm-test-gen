"""A version is returned only when the build file declares one exact version inside a spec."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.build_range import build_in_range


class BuildRangeTest(unittest.TestCase):
    def test_exact_version_inside_range_returns_version(self) -> None:
        text = '{"dependencies":{"embabel":"1.2.3"}}'
        self.assertEqual(build_in_range(text, "embabel", "[1.2,1.3)"), "1.2.3")

    def test_caret_version_raises(self) -> None:
        text = '{"dependencies":{"embabel":"^1.2.3"}}'
        with self.assertRaises(ValueError):
            build_in_range(text, "embabel", "[1.2,1.3)")

    def test_version_outside_range_raises(self) -> None:
        text = '{"dependencies":{"embabel":"1.3.0"}}'
        with self.assertRaises(ValueError):
            build_in_range(text, "embabel", "[1.2,1.3)")

    def test_module_calls_exact_pin_and_accept_version(self) -> None:
        source = (ROOT / "src" / "slm_test_gen" / "build_range.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("exact_pin", source)
        self.assertIn("accept_version", source)
        self.assertIn("declared_pin", source)
        self.assertIn("version_range", source)
        self.assertNotIn("json.loads", source)
        self.assertNotIn("def accept_version", source)
        self.assertNotIn("def exact_pin", source)
        self.assertNotIn("read_dependency_pin", source)


if __name__ == "__main__":
    unittest.main()
