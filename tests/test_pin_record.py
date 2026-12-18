"""Pinned file records keep a commit sha, a byte size, and a content digest."""

from __future__ import annotations

import unittest

from slm_test_gen.pin_record import pinned_file

VALID_SHA = "0123456789abcdef0123456789abcdef01234567"
VALID_DIGEST = "ab" * 32


class PinRecordTest(unittest.TestCase):
    def test_valid_record_returned_unchanged(self) -> None:
        self.assertEqual(len(VALID_SHA), 40)
        self.assertEqual(len(VALID_DIGEST), 64)
        record = pinned_file(VALID_SHA, 12, VALID_DIGEST)
        self.assertEqual(
            record,
            {"sha": VALID_SHA, "size": 12, "digest": VALID_DIGEST},
        )
        self.assertIs(record["sha"], VALID_SHA)
        self.assertEqual(record["size"], 12)
        self.assertIs(record["digest"], VALID_DIGEST)
        zero = pinned_file(VALID_SHA, 0, VALID_DIGEST)
        self.assertEqual(zero["size"], 0)
        self.assertIs(zero["digest"], VALID_DIGEST)

    def test_bool_size_raises(self) -> None:
        for size in (True, False):
            with self.subTest(size=size):
                with self.assertRaises(ValueError):
                    pinned_file(VALID_SHA, size, VALID_DIGEST)

    def test_negative_size_raises(self) -> None:
        with self.assertRaises(ValueError):
            pinned_file(VALID_SHA, -1, VALID_DIGEST)

    def test_non_string_digest_raises(self) -> None:
        for digest in (None, b"aa", 12):
            with self.subTest(digest=digest):
                with self.assertRaises(ValueError):
                    pinned_file(VALID_SHA, 12, digest)

    def test_uppercase_digest_raises(self) -> None:
        mixed = "A" + "b" * 63
        for digest in ("A" * 64, mixed, VALID_DIGEST[:-1] + "F"):
            with self.subTest(digest=digest):
                self.assertEqual(len(digest), 64)
                with self.assertRaises(ValueError):
                    pinned_file(VALID_SHA, 12, digest)

    def test_short_digest_raises(self) -> None:
        short = "a" * 63
        self.assertEqual(len(short), 63)
        for digest in ("abc", short):
            with self.subTest(digest=digest):
                with self.assertRaises(ValueError):
                    pinned_file(VALID_SHA, 12, digest)

    def test_invalid_sha_raises(self) -> None:
        with self.assertRaises(ValueError):
            pinned_file("abc", 12, VALID_DIGEST)


if __name__ == "__main__":
    unittest.main()
