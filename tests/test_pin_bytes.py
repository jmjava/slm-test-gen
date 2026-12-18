"""Fetched bytes must match the pinned bytes before a caller is kept."""

from __future__ import annotations

import unittest

from slm_test_gen.pin_bytes import same_bytes


class _Exploding:
    def __eq__(self, other: object) -> bool:
        raise AssertionError("compared before type check")


class PinBytesTest(unittest.TestCase):
    def test_equal_class_bytes_return_the_first_value(self) -> None:
        pinned = b"class A {}"
        fetched = b"class A {}"
        self.assertIs(same_bytes(pinned, fetched), pinned)

    def test_equal_distinct_objects_return_pinned(self) -> None:
        pinned = b"class A {}"
        fetched = bytes(bytearray(pinned))
        self.assertIsNot(pinned, fetched)
        self.assertEqual(pinned, fetched)
        self.assertIs(same_bytes(pinned, fetched), pinned)

    def test_empty_bytes_return_pinned(self) -> None:
        pinned = b""
        fetched = bytes(bytearray(pinned))
        self.assertIs(same_bytes(pinned, fetched), pinned)

    def test_str_raises(self) -> None:
        for pinned, fetched in (
            ("class A {}", b"class A {}"),
            (b"class A {}", "class A {}"),
            ("class A {}", "class A {}"),
        ):
            with self.subTest(pinned=type(pinned).__name__, fetched=type(fetched).__name__):
                with self.assertRaises(ValueError):
                    same_bytes(pinned, fetched)

    def test_bytearray_raises_even_when_contents_match(self) -> None:
        pinned = b"class A {}"
        as_array = bytearray(pinned)
        self.assertEqual(pinned, as_array)
        for left, right in ((pinned, as_array), (as_array, pinned), (as_array, as_array)):
            with self.subTest(left=type(left).__name__, right=type(right).__name__):
                with self.assertRaises(ValueError):
                    same_bytes(left, right)

    def test_non_bytes_raise_before_comparison(self) -> None:
        exploding = _Exploding()
        for pinned, fetched in (
            (exploding, b"class A {}"),
            (b"class A {}", exploding),
            (exploding, exploding),
            (None, b"class A {}"),
            (b"class A {}", None),
            (1, b"class A {}"),
            (b"class A {}", 1),
        ):
            with self.subTest(pinned=type(pinned).__name__, fetched=type(fetched).__name__):
                with self.assertRaises(ValueError):
                    same_bytes(pinned, fetched)

    def test_unequal_bytes_raise(self) -> None:
        cases = (
            (b"class A {}", b"class B {}"),
            (b"class A", b"class A {}"),
            (b"class A {}", b"class A {"),
            (b"", b"class A {}"),
            (b"class A {}", b""),
        )
        for pinned, fetched in cases:
            with self.subTest(length=(len(pinned), len(fetched))):
                with self.assertRaises(ValueError):
                    same_bytes(pinned, fetched)

    def test_mismatch_error_omits_byte_values(self) -> None:
        pinned = b"PINNED-SECRET-VALUE"
        fetched = b"FETCHED-OTHER-VALUE"
        with self.assertRaises(ValueError) as caught:
            same_bytes(pinned, fetched)
        message = str(caught.exception)
        self.assertNotIn("PINNED-SECRET-VALUE", message)
        self.assertNotIn("FETCHED-OTHER-VALUE", message)
        self.assertNotIn(repr(pinned), message)
        self.assertNotIn(repr(fetched), message)

    def test_type_error_omits_values(self) -> None:
        text = "PINNED-SECRET-VALUE"
        with self.assertRaises(ValueError) as caught:
            same_bytes(text, bytearray(b"FETCHED-OTHER-VALUE"))
        message = str(caught.exception)
        self.assertNotIn(text, message)
        self.assertNotIn("FETCHED-OTHER-VALUE", message)


if __name__ == "__main__":
    unittest.main()
