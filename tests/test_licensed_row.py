"""A payload license is attached to a new caller row."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.licensed_row import licensed_row


class LicensedRowTest(unittest.TestCase):
    def test_mit_payload_returns_repo_and_license(self) -> None:
        row = {"repo": "acme/app"}
        payload = {"license": {"spdx_id": "MIT"}}
        result = licensed_row(row, payload)
        self.assertEqual(result, {"repo": "acme/app", "license": "MIT"})
        self.assertIsNot(result, row)
        self.assertEqual(row, {"repo": "acme/app"})
        self.assertNotIn("license", row)

    def test_gpl_payload_raises(self) -> None:
        row = {"repo": "acme/app"}
        with self.assertRaises(ValueError) as caught:
            licensed_row(row, {"license": {"spdx_id": "GPL-3.0"}})
        self.assertEqual(str(caught.exception), "SPDX id is not allowed")
        self.assertEqual(row, {"repo": "acme/app"})

    def test_null_license_raises(self) -> None:
        row = {"repo": "acme/app"}
        with self.assertRaises(ValueError) as caught:
            licensed_row(row, {"license": None})
        self.assertEqual(str(caught.exception), "repository is unlicensed")
        self.assertEqual(row, {"repo": "acme/app"})

    def test_module_calls_admit_and_record_without_allowlist(self) -> None:
        source = (ROOT / "src" / "slm_test_gen" / "licensed_row.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("ALLOWED_SPDX", source)
        self.assertIn("from slm_test_gen.license_gate import admit_license", source)
        self.assertIn("from slm_test_gen.license_record import record_license", source)
        self.assertIn("admit_license(payload)", source)
        self.assertIn("record_license(", source)


if __name__ == "__main__":
    unittest.main()
