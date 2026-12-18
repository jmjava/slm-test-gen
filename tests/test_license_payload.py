"""An unlicensed repository is rejected from its GitHub license payload."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.license_payload import read_spdx


def _payload(spdx_id: object) -> dict[str, object]:
    return {
        "name": "LICENSE",
        "path": "LICENSE",
        "license": {
            "key": "mit",
            "name": "MIT License",
            "spdx_id": spdx_id,
        },
    }


class LicensePayloadTest(unittest.TestCase):
    def test_spdx_id_is_returned_unchanged(self) -> None:
        for spdx_id in (
            "MIT",
            "Apache-2.0",
            "BSD-2-Clause",
            "BSD-3-Clause",
            "GPL-3.0",
            "Unlicense",
            "NOASSERTION",
            "ISC",
            "Apache-2.0 OR MIT",
            " MIT",
            "MIT ",
            " ",
            "\t",
        ):
            with self.subTest(spdx_id=spdx_id):
                payload = _payload(spdx_id)
                self.assertIs(read_spdx(payload), spdx_id)

    def test_extra_payload_fields_are_ignored(self) -> None:
        spdx_id = "MPL-2.0"
        payload = _payload(spdx_id)
        payload["encoding"] = "base64"
        payload["license"]["url"] = "https://api.github.com/licenses/mpl-2.0"
        self.assertIs(read_spdx(payload), spdx_id)

    def test_non_dict_payload_raises(self) -> None:
        for payload in (None, "MIT", 1, ["MIT"], b"MIT", True, False, ("MIT",)):
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError) as caught:
                    read_spdx(payload)
                self.assertEqual(str(caught.exception), "license payload must be a dict")
                self.assertNotIn("unlicensed", str(caught.exception))

    def test_missing_license_key_is_unlicensed(self) -> None:
        with self.assertRaises(ValueError) as caught:
            read_spdx({"name": "LICENSE"})
        self.assertIn("unlicensed", str(caught.exception))
        self.assertEqual(str(caught.exception), "repository is unlicensed")

    def test_null_license_is_unlicensed(self) -> None:
        with self.assertRaises(ValueError) as caught:
            read_spdx({"name": "LICENSE", "license": None})
        self.assertIn("unlicensed", str(caught.exception))
        self.assertEqual(str(caught.exception), "repository is unlicensed")

    def test_missing_spdx_id_is_unlicensed(self) -> None:
        for license_info in (
            {},
            {"key": "other", "name": "Other"},
            {"key": "mit", "name": "MIT License", "spdx_id": None},
        ):
            with self.subTest(license_info=license_info):
                with self.assertRaises(ValueError) as caught:
                    read_spdx({"license": license_info})
                self.assertIn("unlicensed", str(caught.exception))
                self.assertEqual(str(caught.exception), "repository is unlicensed")

    def test_license_must_be_a_dict(self) -> None:
        for license_info in ("MIT", 1, ["MIT"], b"MIT", True, False):
            with self.subTest(license_info=license_info):
                with self.assertRaises(ValueError) as caught:
                    read_spdx({"license": license_info})
                self.assertEqual(str(caught.exception), "license must be a dict")

    def test_spdx_id_must_be_a_string(self) -> None:
        for spdx_id in (1, b"MIT", ["MIT"], True, False, {"id": "MIT"}):
            with self.subTest(spdx_id=spdx_id):
                with self.assertRaises(ValueError) as caught:
                    read_spdx(_payload(spdx_id))
                self.assertEqual(str(caught.exception), "spdx_id must be a string")

    def test_empty_spdx_id_raises(self) -> None:
        with self.assertRaises(ValueError) as caught:
            read_spdx(_payload(""))
        self.assertEqual(str(caught.exception), "spdx_id must be a non-empty string")
        self.assertNotIn("unlicensed", str(caught.exception))

    def test_forbidden_characters_raise(self) -> None:
        for spdx_id in ("MIT\n", "MIT\r", "MIT\x00", "\n", "\r", "\x00", "MI\nT", "A\rB\x00"):
            with self.subTest(spdx_id=spdx_id):
                with self.assertRaises(ValueError) as caught:
                    read_spdx(_payload(spdx_id))
                self.assertEqual(
                    str(caught.exception),
                    "spdx_id must not contain a newline, carriage return, or NUL",
                )

    def test_module_does_not_import_license_allow(self) -> None:
        source = (ROOT / "src" / "slm_test_gen" / "license_payload.py").read_text(encoding="utf-8")
        self.assertNotIn("license_allow", source)
        self.assertNotIn("ALLOWED_SPDX", source)
        self.assertNotIn("require_license", source)


if __name__ == "__main__":
    unittest.main()
