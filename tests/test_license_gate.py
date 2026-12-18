"""An allowlisted license is admitted from a GitHub license payload."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.license_gate import admit_license


class LicenseGateTest(unittest.TestCase):
    def test_mit_payload_returns_mit(self) -> None:
        payload = {"license": {"spdx_id": "MIT"}}
        self.assertIs(admit_license(payload), "MIT")

    def test_gpl_payload_raises(self) -> None:
        with self.assertRaises(ValueError) as caught:
            admit_license({"license": {"spdx_id": "GPL-3.0"}})
        self.assertEqual(str(caught.exception), "SPDX id is not allowed")

    def test_null_license_raises(self) -> None:
        with self.assertRaises(ValueError) as caught:
            admit_license({"license": None})
        self.assertEqual(str(caught.exception), "repository is unlicensed")

    def test_module_does_not_copy_the_allowlist(self) -> None:
        source = (ROOT / "src" / "slm_test_gen" / "license_gate.py").read_text(encoding="utf-8")
        self.assertNotIn("ALLOWED_SPDX", source)
        self.assertIn("read_spdx", source)
        self.assertIn("require_license", source)
        self.assertIn("license_payload", source)
        self.assertIn("license_allow", source)


if __name__ == "__main__":
    unittest.main()
