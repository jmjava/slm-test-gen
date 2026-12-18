"""Commit pins are exactly 40 lowercase hex characters."""

from __future__ import annotations

import unittest

from slm_test_gen.source_pin import require_pin

VALID = "0123456789abcdef0123456789abcdef01234567"


class SourcePinTest(unittest.TestCase):
    def test_valid_pin_returned_unchanged(self) -> None:
        self.assertEqual(len(VALID), 40)
        self.assertIs(require_pin(VALID), VALID)

    def test_non_string_raises(self) -> None:
        for pin in (None, 123, VALID.encode()):
            with self.subTest(pin=pin):
                with self.assertRaises(ValueError):
                    require_pin(pin)

    def test_blank_pin_raises(self) -> None:
        for pin in ("", "   ", "\t"):
            with self.subTest(pin=pin):
                with self.assertRaises(ValueError):
                    require_pin(pin)

    def test_short_pin_raises(self) -> None:
        short = "0123456789abcdef0123456789abcdef0123456"
        self.assertEqual(len(short), 39)
        for pin in ("abc", short):
            with self.subTest(pin=pin):
                with self.assertRaises(ValueError):
                    require_pin(pin)

    def test_uppercase_pin_raises(self) -> None:
        mixed = "0123456789ABCDEF0123456789ABCDEF01234567"
        for pin in (mixed, "A" * 40, VALID[:-1] + "A"):
            with self.subTest(pin=pin):
                with self.assertRaises(ValueError):
                    require_pin(pin)

    def test_newline_raises(self) -> None:
        for pin in (VALID + "\n", VALID[:20] + "\n" + VALID[20:], "\n"):
            with self.subTest(pin=repr(pin)):
                with self.assertRaises(ValueError):
                    require_pin(pin)

    def test_carriage_return_raises(self) -> None:
        for pin in (VALID + "\r", "\r", VALID[:10] + "\r" + VALID[10:]):
            with self.subTest(pin=repr(pin)):
                with self.assertRaises(ValueError):
                    require_pin(pin)

    def test_nul_raises(self) -> None:
        for pin in (VALID + "\x00", "\x00", VALID[:10] + "\x00" + VALID[10:]):
            with self.subTest(pin=repr(pin)):
                with self.assertRaises(ValueError):
                    require_pin(pin)

    def test_long_and_non_hex_raise(self) -> None:
        long_pin = VALID + "a"
        non_hex = VALID[:-1] + "g"
        self.assertEqual(len(long_pin), 41)
        self.assertEqual(len(non_hex), 40)
        for pin in (long_pin, non_hex, " " + VALID):
            with self.subTest(pin=pin):
                with self.assertRaises(ValueError):
                    require_pin(pin)


if __name__ == "__main__":
    unittest.main()
