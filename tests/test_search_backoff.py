"""GitHub code search waits only on 403 and 429, and only for three attempts."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.search_backoff import backoff_seconds


class SearchBackoffTest(unittest.TestCase):
    def test_rate_limit_doubles_through_attempt_three(self) -> None:
        for status in (403, 429):
            self.assertEqual(backoff_seconds(status, 1), 2)
            self.assertEqual(backoff_seconds(status, 2), 4)
            self.assertEqual(backoff_seconds(status, 3), 8)

    def test_other_statuses_wait_zero(self) -> None:
        for status in (0, 200, 201, 401, 404, 500, 502):
            for attempt in (1, 2, 3):
                self.assertEqual(backoff_seconds(status, attempt), 0)

    def test_attempt_four_or_more_is_refused(self) -> None:
        for status in (403, 429, 200, 404):
            for attempt in (4, 5, 100):
                with self.assertRaises(ValueError):
                    backoff_seconds(status, attempt)

    def test_attempt_below_one_is_refused(self) -> None:
        for status in (403, 429, 200):
            for attempt in (0, -1):
                with self.assertRaises(ValueError):
                    backoff_seconds(status, attempt)

    def test_non_int_raises_before_a_wait_is_chosen(self) -> None:
        cases = (
            (403.0, 1),
            ("403", 1),
            (None, 1),
            (403, 1.0),
            (403, "1"),
            (403, None),
            (True, 1),
            (False, 1),
            (403, True),
            (403, False),
            (429, True),
            ("403", 4),
            (True, True),
        )
        for status, attempt in cases:
            with self.assertRaises(ValueError):
                backoff_seconds(status, attempt)


if __name__ == "__main__":
    unittest.main()
