"""A third-party caller is kept only for a known SPDX id."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.license_allow import ALLOWED_SPDX, require_license

LICENSE_TEXT = "Permission is hereby granted, free of charge"


class LicenseAllowTest(unittest.TestCase):
    def test_known_ids_are_returned_unchanged(self) -> None:
        for spdx_id in ("MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause"):
            with self.subTest(spdx_id=spdx_id):
                self.assertIs(require_license(spdx_id), spdx_id)

    def test_allowed_ids_are_the_four_exact_names(self) -> None:
        self.assertEqual(
            ALLOWED_SPDX,
            frozenset({
                "MIT",
                "Apache-2.0",
                "BSD-2-Clause",
                "BSD-3-Clause",
            }),
        )

    def test_non_string_raises_before_a_row_is_stored(self) -> None:
        rows: list[dict[str, str]] = []
        for spdx_id in (None, 1, b"MIT", ["MIT"], True, False):
            with self.subTest(spdx_id=spdx_id):
                with self.assertRaises(ValueError) as caught:
                    rows.append({"spdx_id": require_license(spdx_id)})
                self.assertEqual(str(caught.exception), "SPDX id must be a string")
        self.assertEqual(rows, [])

    def test_blank_id_raises_before_a_row_is_stored(self) -> None:
        rows: list[dict[str, str]] = []
        for spdx_id in ("", " ", "\t", "\n", " \t\n"):
            with self.subTest(spdx_id=spdx_id):
                with self.assertRaises(ValueError) as caught:
                    rows.append({"spdx_id": require_license(spdx_id)})
                self.assertEqual(str(caught.exception), "SPDX id is blank")
        self.assertEqual(rows, [])

    def test_other_id_raises_before_a_row_is_stored(self) -> None:
        rows: list[dict[str, str]] = []
        for spdx_id in (
            "GPL-3.0",
            "BSD",
            "mit",
            "Apache-2.0 ",
            " MIT",
            "BSD-2-Clause-Views",
            "Apache-2.0 OR MIT",
            "Unlicense",
            "ISC",
            "MPL-2.0",
            "MIT\n",
            LICENSE_TEXT,
        ):
            with self.subTest(spdx_id=spdx_id):
                with self.assertRaises(ValueError) as caught:
                    rows.append({"spdx_id": require_license(spdx_id)})
                self.assertEqual(str(caught.exception), "SPDX id is not allowed")
                self.assertNotIn(LICENSE_TEXT, str(caught.exception))
        self.assertEqual(rows, [])

    def test_module_does_not_include_license_text(self) -> None:
        source = (ROOT / "src" / "slm_test_gen" / "license_allow.py").read_text(encoding="utf-8")
        self.assertNotIn(LICENSE_TEXT, source)
        self.assertNotIn("Apache License", source)
        self.assertNotIn("Redistribution and use", source)


if __name__ == "__main__":
    unittest.main()
