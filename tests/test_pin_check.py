"""Pinned bytes must match the recorded size and SHA-256 digest."""

from __future__ import annotations

import hashlib
import unittest
from unittest.mock import patch

from slm_test_gen.pin_check import check_pin
from slm_test_gen.pin_digest import digest_matches

SHA = "0123456789abcdef0123456789abcdef01234567"
EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
_MISSING = object()


class _BadSize:
    def __eq__(self, other: object) -> bool:
        raise AssertionError("size compared")

    def __int__(self) -> int:
        raise AssertionError("size coerced")


def _record(
    data: bytes,
    sha: str = SHA,
    *,
    size: object = _MISSING,
    digest: object = _MISSING,
) -> dict[str, object]:
    if size is _MISSING:
        size = len(data)
    if digest is _MISSING:
        digest = hashlib.sha256(data).hexdigest()
    return {"sha": sha, "size": size, "digest": digest}


class PinCheckTest(unittest.TestCase):
    def test_matching_digest_returns_the_sha(self) -> None:
        data = b"class A {}"
        digest = hashlib.sha256(data).hexdigest()
        self.assertEqual(len(digest), 64)
        self.assertEqual(digest, digest.lower())
        sha = SHA
        record = {"sha": sha, "size": len(data), "digest": digest}
        self.assertIs(check_pin(record, data), sha)
        self.assertIsNot(check_pin(record, data), digest)

    def test_empty_bytes_match_known_sha256(self) -> None:
        data = b""
        self.assertEqual(hashlib.sha256(data).hexdigest(), EMPTY_SHA256)
        sha = SHA
        record = {"sha": sha, "size": 0, "digest": EMPTY_SHA256}
        self.assertIs(check_pin(record, data), sha)

    def test_digest_matches_is_called_with_the_record_digest(self) -> None:
        data = b"class A {}"
        digest = hashlib.sha256(data).hexdigest()
        record = _record(data, digest=digest)
        with patch("slm_test_gen.pin_check.digest_matches", wraps=digest_matches) as wrapped:
            self.assertIs(check_pin(record, data), SHA)
        wrapped.assert_called_once_with(data, digest)

    def test_non_dict_record_raises_before_digest(self) -> None:
        data = b"class A {}"
        values = ("record", None, [], data, 1, True)
        for record in values:
            with self.subTest(kind=type(record).__name__):
                with patch("slm_test_gen.pin_check.digest_matches") as digest:
                    digest.side_effect = AssertionError("digest checked")
                    with self.assertRaises(ValueError):
                        check_pin(record, data)
                    digest.assert_not_called()

    def test_non_bytes_data_raises_before_digest(self) -> None:
        payload = b"class A {}"
        record = _record(payload)
        values = (
            "class A {}",
            bytearray(payload),
            memoryview(payload),
            None,
            1,
            True,
            [payload],
        )
        for data in values:
            with self.subTest(kind=type(data).__name__):
                with patch("slm_test_gen.pin_check.digest_matches") as digest:
                    digest.side_effect = AssertionError("digest checked")
                    with self.assertRaises(ValueError):
                        check_pin(record, data)
                    digest.assert_not_called()

    def test_bool_size_raises_before_digest(self) -> None:
        cases = ((True, b"x"), (False, b""))
        for size, data in cases:
            with self.subTest(size=size, length=len(data)):
                self.assertEqual(size, len(data))
                record = _record(data, size=size)
                with patch("slm_test_gen.pin_check.digest_matches") as digest:
                    digest.side_effect = AssertionError("digest checked")
                    with self.assertRaises(ValueError):
                        check_pin(record, data)
                    digest.assert_not_called()

    def test_non_int_size_raises_before_comparison(self) -> None:
        data = b"class A {}"
        for size in (1.0, "11", None, _BadSize()):
            with self.subTest(kind=type(size).__name__):
                record = _record(data, size=size)
                with patch("slm_test_gen.pin_check.digest_matches") as digest:
                    digest.side_effect = AssertionError("digest checked")
                    with self.assertRaises(ValueError):
                        check_pin(record, data)
                    digest.assert_not_called()

    def test_size_mismatch_raises_before_digest_and_omits_data(self) -> None:
        data = b"PINNED-SECRET-VALUE"
        digest = hashlib.sha256(data).hexdigest()
        for size in (0, len(data) - 1, len(data) + 1, -1):
            with self.subTest(size=size):
                record = _record(data, size=size, digest=digest)
                with patch("slm_test_gen.pin_check.digest_matches") as checked:
                    checked.side_effect = AssertionError("digest checked")
                    with self.assertRaises(ValueError) as caught:
                        check_pin(record, data)
                    checked.assert_not_called()
                message = str(caught.exception)
                self.assertNotIn("PINNED-SECRET-VALUE", message)
                self.assertNotIn(repr(data), message)
                self.assertNotIn(digest, message)

    def test_digest_mismatch_raises_and_omits_data(self) -> None:
        data = b"PINNED-SECRET-VALUE"
        digest = "ab" * 32
        computed = hashlib.sha256(data).hexdigest()
        self.assertNotEqual(computed, digest)
        record = _record(data, digest=digest)
        with self.assertRaises(ValueError) as caught:
            check_pin(record, data)
        message = str(caught.exception)
        self.assertNotIn("PINNED-SECRET-VALUE", message)
        self.assertNotIn(repr(data), message)
        self.assertNotIn(digest, message)
        self.assertNotIn(computed, message)

    def test_invalid_digest_raises(self) -> None:
        data = b"class A {}"
        digest = "AB" * 32
        record = _record(data, digest=digest)
        with self.assertRaises(ValueError) as caught:
            check_pin(record, data)
        message = str(caught.exception)
        self.assertNotIn("class A {}", message)
        self.assertNotIn(digest, message)
        self.assertNotIn(digest.lower(), message)


if __name__ == "__main__":
    unittest.main()
