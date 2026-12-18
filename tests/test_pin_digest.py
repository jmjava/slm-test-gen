"""Fetched bytes must match the pinned SHA-256 digest."""

from __future__ import annotations

import hashlib
import unittest
from unittest.mock import patch

from slm_test_gen.pin_digest import digest_matches


class PinDigestTest(unittest.TestCase):
    def test_matching_digest_returns_the_digest(self) -> None:
        data = b"class A {}"
        digest = hashlib.sha256(data).hexdigest()
        self.assertIs(digest_matches(data, digest), digest)

    def test_empty_bytes_match_known_sha256(self) -> None:
        digest = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        self.assertIs(digest_matches(b"", digest), digest)

    def test_equal_distinct_digest_object_is_returned(self) -> None:
        data = b"class A {}"
        digest = hashlib.sha256(data).hexdigest()
        copy = "".join(digest)
        self.assertIsNot(copy, digest)
        self.assertIs(digest_matches(data, copy), copy)

    def test_non_bytes_raise_before_hash(self) -> None:
        digest = "a" * 64
        values = (
            "class A {}",
            bytearray(b"class A {}"),
            memoryview(b"class A {}"),
            None,
            1,
            True,
            ["class"],
        )
        for value in values:
            with self.subTest(kind=type(value).__name__):
                with patch("slm_test_gen.pin_digest.hashlib.sha256") as sha256:
                    sha256.side_effect = AssertionError("hash computed")
                    with self.assertRaises(ValueError):
                        digest_matches(value, digest)
                    sha256.assert_not_called()

    def test_non_bytes_raise_before_hash_even_if_digest_is_invalid(self) -> None:
        with patch("slm_test_gen.pin_digest.hashlib.sha256") as sha256:
            sha256.side_effect = AssertionError("hash computed")
            with self.assertRaises(ValueError):
                digest_matches("not-bytes", "NOT-A-DIGEST")
            sha256.assert_not_called()

    def test_digest_must_be_64_lowercase_hex(self) -> None:
        data = b"class A {}"
        good = hashlib.sha256(data).hexdigest()
        bad = (
            good.upper(),
            good[:-1],
            good + "a",
            "g" * 64,
            "A" * 64,
            good[:32] + "G" + good[33:],
            "",
            " " * 64,
            good[:63] + "\n",
            None,
            good.encode(),
            0,
            bytearray(good.encode()),
        )
        for digest in bad:
            label = digest if isinstance(digest, str) else type(digest).__name__
            with self.subTest(digest=label):
                with self.assertRaises(ValueError):
                    digest_matches(data, digest)

    def test_uppercase_hex_of_the_same_hash_is_rejected(self) -> None:
        data = b"class A {}"
        digest = hashlib.sha256(data).hexdigest().upper()
        with self.assertRaises(ValueError):
            digest_matches(data, digest)

    def test_mismatch_error_omits_data_and_digest(self) -> None:
        data = b"PINNED-SECRET-VALUE"
        digest = "ab" * 32
        computed = hashlib.sha256(data).hexdigest()
        self.assertNotEqual(computed, digest)
        with self.assertRaises(ValueError) as caught:
            digest_matches(data, digest)
        message = str(caught.exception)
        self.assertNotIn("PINNED-SECRET-VALUE", message)
        self.assertNotIn(digest, message)
        self.assertNotIn(computed, message)
        self.assertNotIn(repr(data), message)

    def test_type_error_omits_values(self) -> None:
        text = "PINNED-SECRET-VALUE"
        digest = "ab" * 32
        with self.assertRaises(ValueError) as caught:
            digest_matches(text, digest)
        message = str(caught.exception)
        self.assertNotIn(text, message)
        self.assertNotIn(digest, message)

    def test_invalid_digest_error_omits_digest(self) -> None:
        data = b"class A {}"
        digest = "AB" * 32
        with self.assertRaises(ValueError) as caught:
            digest_matches(data, digest)
        message = str(caught.exception)
        self.assertNotIn(digest, message)
        self.assertNotIn(digest.lower(), message)


if __name__ == "__main__":
    unittest.main()
