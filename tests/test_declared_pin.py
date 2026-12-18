"""A version is returned only when the build file declares one exact version."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.declared_pin import exact_pin


class DeclaredPinTest(unittest.TestCase):
    def test_exact_package_json_returns_version(self) -> None:
        text = '{"dependencies":{"embabel":"1.2.3"}}'
        self.assertEqual(exact_pin(text, "embabel"), "1.2.3")

    def test_caret_version_raises(self) -> None:
        text = '{"dependencies":{"embabel":"^1.2.3"}}'
        with self.assertRaises(ValueError) as caught:
            exact_pin(text, "embabel")
        self.assertEqual(
            str(caught.exception),
            "version must be a non-empty string of digits and dots",
        )

    def test_missing_library_names_the_library(self) -> None:
        text = '{"dependencies":{"other":"9.9.9"}}'
        with self.assertRaises(ValueError) as caught:
            exact_pin(text, "missing-lib")
        self.assertEqual(str(caught.exception), "no dependency declares missing-lib")
        self.assertIn("missing-lib", str(caught.exception))

    def test_module_does_not_copy_the_version_parser_or_digit_check(self) -> None:
        source = (ROOT / "src" / "slm_test_gen" / "declared_pin.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("json.loads", source)
        self.assertNotIn("_DIGITS_AND_DOTS", source)
        self.assertNotIn("0123456789.", source)
        self.assertIn("read_dependency_pin", source)
        self.assertIn("require_declared", source)
        self.assertIn("dependency_pin", source)
        self.assertIn("version_declared", source)


if __name__ == "__main__":
    unittest.main()
