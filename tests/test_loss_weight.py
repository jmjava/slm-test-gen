"""Scale a loss by a row weight that a trainer could multiply by."""

from __future__ import annotations

import builtins
import pathlib
import unittest
from unittest.mock import patch

from slm_test_gen.loss_weight import weighted_loss


class _Exploding:
    """Explodes if a check multiplies the loss or coerces it."""

    def __float__(self) -> float:
        raise AssertionError("loss was coerced")

    def __mul__(self, other: object) -> object:
        raise AssertionError("loss was multiplied")

    def __rmul__(self, other: object) -> object:
        raise AssertionError("loss was multiplied")


class LossWeightTest(unittest.TestCase):
    def test_two_times_one_half_is_one(self) -> None:
        self.assertEqual(weighted_loss(2.0, 0.5), 1.0)
        self.assertIsInstance(weighted_loss(2.0, 0.5), float)

    def test_int_loss_keeps_an_int_product_when_weight_is_int(self) -> None:
        self.assertEqual(weighted_loss(2, 1), 2)
        self.assertIsInstance(weighted_loss(2, 1), int)

    def test_zero_loss_is_allowed(self) -> None:
        self.assertEqual(weighted_loss(0, 0.5), 0.0)
        self.assertEqual(weighted_loss(0.0, 1), 0.0)

    def test_fractional_weight_scales_the_loss(self) -> None:
        self.assertEqual(weighted_loss(4, 0.25), 1.0)
        self.assertEqual(weighted_loss(1.0, 1 / 3), 1 / 3)

    def test_product_uses_the_weight_require_weight_returns(self) -> None:
        with patch("slm_test_gen.loss_weight.require_weight", return_value=0.5) as required:
            self.assertEqual(weighted_loss(2.0, 0.25), 1.0)
        required.assert_called_once_with(0.25)

    def test_bool_loss_raises_before_multiplication(self) -> None:
        for loss in (True, False):
            with self.subTest(loss=loss):
                with self.assertRaises(ValueError) as caught:
                    weighted_loss(loss, 0.5)
                self.assertEqual(str(caught.exception), "loss must be an int or a float")
                with self.assertRaises(ValueError) as caught_exploding:
                    weighted_loss(loss, _Exploding())
                self.assertEqual(
                    str(caught_exploding.exception),
                    "loss must be an int or a float",
                )

    def test_nan_loss_raises_before_multiplication(self) -> None:
        with self.assertRaises(ValueError) as caught:
            weighted_loss(float("nan"), 0.5)
        self.assertEqual(str(caught.exception), "loss must be finite")
        with self.assertRaises(ValueError) as caught_exploding:
            weighted_loss(float("nan"), _Exploding())
        self.assertEqual(str(caught_exploding.exception), "loss must be finite")

    def test_infinite_loss_raises(self) -> None:
        for loss in (float("inf"), float("-inf")):
            with self.subTest(loss=loss):
                with self.assertRaises(ValueError) as caught:
                    weighted_loss(loss, 0.5)
                self.assertEqual(str(caught.exception), "loss must be finite")

    def test_negative_loss_raises_before_multiplication(self) -> None:
        for loss in (-1, -0.5, -1 / 3):
            with self.subTest(loss=loss):
                with self.assertRaises(ValueError) as caught:
                    weighted_loss(loss, 0.5)
                self.assertEqual(str(caught.exception), "loss must be at least 0")
                with self.assertRaises(ValueError) as caught_exploding:
                    weighted_loss(loss, _Exploding())
                self.assertEqual(str(caught_exploding.exception), "loss must be at least 0")

    def test_non_numeric_loss_is_not_coerced_or_multiplied(self) -> None:
        for loss in ("1.0", None, _Exploding()):
            with self.subTest(loss=loss):
                with self.assertRaises(ValueError) as caught:
                    weighted_loss(loss, 0.5)
                self.assertEqual(str(caught.exception), "loss must be an int or a float")

    def test_invalid_weight_raises_before_multiplication(self) -> None:
        range_error = "weight must be greater than 0 and at most 1"
        cases = (
            (0, range_error),
            (0.0, range_error),
            (-1, range_error),
            (2, range_error),
            (1.1, range_error),
            (float("nan"), "weight must be finite"),
            (float("inf"), "weight must be finite"),
            (True, "weight must be an int or a float"),
            (False, "weight must be an int or a float"),
            ("0.5", "weight must be an int or a float"),
        )
        for weight, message in cases:
            with self.subTest(weight=weight):
                with self.assertRaises(ValueError) as caught:
                    weighted_loss(2.0, weight)
                self.assertEqual(str(caught.exception), message)

    def test_does_not_read_a_model_file(self) -> None:
        def fail_open(*args: object, **kwargs: object) -> object:
            raise AssertionError("model file was opened")

        with (
            patch.object(builtins, "open", fail_open),
            patch.object(pathlib.Path, "read_text", fail_open),
            patch.object(pathlib.Path, "read_bytes", fail_open),
        ):
            self.assertEqual(weighted_loss(2.0, 0.5), 1.0)


if __name__ == "__main__":
    unittest.main()
