"""A row weight is returned only when a trainer could multiply by it."""

from __future__ import annotations

import unittest

from slm_test_gen.weight_check import require_weight


class _ScalingWeight:
    """Explodes if a check coerces the weight or multiplies it into a row."""

    def __float__(self) -> float:
        raise AssertionError("weight was coerced")

    def __mul__(self, other: object) -> object:
        raise AssertionError("row was scaled")

    def __rmul__(self, other: object) -> object:
        raise AssertionError("row was scaled")

    def __le__(self, other: object) -> bool:
        raise AssertionError("row was scaled")

    def __gt__(self, other: object) -> bool:
        raise AssertionError("row was scaled")


class WeightCheckTest(unittest.TestCase):
    def test_one_is_returned_unchanged(self) -> None:
        self.assertIs(require_weight(1), 1)
        self.assertIsInstance(require_weight(1), int)
        self.assertNotIsInstance(require_weight(1), bool)

    def test_one_third_is_returned_unchanged(self) -> None:
        one_third = 1 / 3
        self.assertIs(require_weight(one_third), one_third)

    def test_float_one_is_returned_unchanged(self) -> None:
        one = 1.0
        self.assertIs(require_weight(one), one)

    def test_zero_raises_before_any_row_is_scaled(self) -> None:
        row = {"response": "keep", "weight": 0}
        for weight in (0, 0.0):
            with self.subTest(weight=weight):
                with self.assertRaises(ValueError) as caught:
                    require_weight(weight)
                self.assertEqual(
                    str(caught.exception),
                    "weight must be greater than 0 and at most 1",
                )
        self.assertEqual(row, {"response": "keep", "weight": 0})

    def test_negative_number_raises_before_any_row_is_scaled(self) -> None:
        for weight in (-1, -0.5, -1 / 3):
            with self.subTest(weight=weight):
                with self.assertRaises(ValueError) as caught:
                    require_weight(weight)
                self.assertEqual(
                    str(caught.exception),
                    "weight must be greater than 0 and at most 1",
                )

    def test_nan_raises_before_any_row_is_scaled(self) -> None:
        with self.assertRaises(ValueError) as caught:
            require_weight(float("nan"))
        self.assertEqual(str(caught.exception), "weight must be finite")

    def test_positive_infinity_raises_before_any_row_is_scaled(self) -> None:
        with self.assertRaises(ValueError) as caught:
            require_weight(float("inf"))
        self.assertEqual(str(caught.exception), "weight must be finite")

    def test_bool_raises_before_any_row_is_scaled(self) -> None:
        for weight in (True, False):
            with self.subTest(weight=weight):
                with self.assertRaises(ValueError) as caught:
                    require_weight(weight)
                self.assertEqual(str(caught.exception), "weight must be an int or a float")

    def test_str_raises_before_any_row_is_scaled(self) -> None:
        for weight in ("1", "0.5", "1/3"):
            with self.subTest(weight=weight):
                with self.assertRaises(ValueError) as caught:
                    require_weight(weight)
                self.assertEqual(str(caught.exception), "weight must be an int or a float")
                self.assertNotIn(weight, str(caught.exception))

    def test_above_one_raises(self) -> None:
        for weight in (2, 1.1):
            with self.subTest(weight=weight):
                with self.assertRaises(ValueError) as caught:
                    require_weight(weight)
                self.assertEqual(
                    str(caught.exception),
                    "weight must be greater than 0 and at most 1",
                )

    def test_non_numeric_value_is_not_coerced_or_scaled(self) -> None:
        with self.assertRaises(ValueError) as caught:
            require_weight(_ScalingWeight())
        self.assertEqual(str(caught.exception), "weight must be an int or a float")


if __name__ == "__main__":
    unittest.main()
