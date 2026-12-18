"""An admitted SPDX id is stored on a new caller row."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.license_record import record_license

LICENSE_TEXT = "Permission is hereby granted, free of charge"


class LicenseRecordTest(unittest.TestCase):
    def test_mit_records_license_and_keeps_repo(self) -> None:
        row = {"repo": "acme/app"}
        recorded = record_license(row, "MIT")
        self.assertEqual(recorded, {"repo": "acme/app", "license": "MIT"})
        self.assertIsNot(recorded, row)
        self.assertEqual(row, {"repo": "acme/app"})
        self.assertNotIn("license", row)

    def test_input_row_is_not_mutated(self) -> None:
        row = {"repo": "acme/app", "stars": 3}
        recorded = record_license(row, "Apache-2.0")
        self.assertEqual(row, {"repo": "acme/app", "stars": 3})
        self.assertEqual(
            recorded,
            {"repo": "acme/app", "stars": 3, "license": "Apache-2.0"},
        )

    def test_allowed_ids_are_stored_unchanged(self) -> None:
        for spdx_id in ("MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause"):
            with self.subTest(spdx_id=spdx_id):
                row = {"repo": "acme/app"}
                recorded = record_license(row, spdx_id)
                self.assertEqual(recorded["license"], spdx_id)
                self.assertEqual(recorded["repo"], "acme/app")
                self.assertEqual(row, {"repo": "acme/app"})

    def test_existing_license_key_is_replaced_on_the_copy(self) -> None:
        row = {"repo": "acme/app", "license": "GPL-3.0"}
        recorded = record_license(row, "BSD-3-Clause")
        self.assertEqual(recorded["license"], "BSD-3-Clause")
        self.assertEqual(recorded["repo"], "acme/app")
        self.assertEqual(row["license"], "GPL-3.0")

    def test_gpl_raises_and_leaves_the_row_unchanged(self) -> None:
        row = {"repo": "acme/app"}
        with self.assertRaises(ValueError) as caught:
            record_license(row, "GPL-3.0")
        self.assertEqual(str(caught.exception), "SPDX id is not allowed")
        self.assertEqual(row, {"repo": "acme/app"})

    def test_rejected_spdx_raises_before_a_row_is_stored(self) -> None:
        row = {"repo": "acme/app"}
        for spdx_id in ("", " ", None, 1, "mit", "Apache-2.0 "):
            with self.subTest(spdx_id=spdx_id):
                with self.assertRaises(ValueError):
                    record_license(row, spdx_id)
        self.assertEqual(row, {"repo": "acme/app"})

    def test_row_that_is_not_a_dict_raises(self) -> None:
        for row in (None, "acme/app", [{"repo": "acme/app"}], 1, ("repo",)):
            with self.subTest(row=row):
                with self.assertRaises(ValueError) as caught:
                    record_license(row, "MIT")
                self.assertEqual(str(caught.exception), "row must be a dict")

    def test_module_calls_require_license_and_omits_license_text(self) -> None:
        source = (ROOT / "src" / "slm_test_gen" / "license_record.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("from slm_test_gen.license_allow import require_license", source)
        self.assertIn("require_license(spdx)", source)
        self.assertNotIn(LICENSE_TEXT, source)


if __name__ == "__main__":
    unittest.main()
