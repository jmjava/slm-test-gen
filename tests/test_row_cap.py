"""Per-repository row caps. Invalid maximums fail before any row is kept."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.row_cap import cap_rows


class _UnreadRows(list):
    def __iter__(self):
        raise AssertionError("rows were read")


class RowCapTest(unittest.TestCase):
    def test_keeps_two_from_acme_and_the_other_repo(self) -> None:
        rows = [
            {"repo": "acme/app", "id": 1},
            {"repo": "acme/app", "id": 2},
            {"repo": "acme/app", "id": 3},
            {"repo": "other/lib", "id": 4},
        ]
        result = cap_rows(rows, 2)
        self.assertEqual(result, [rows[0], rows[1], rows[3]])
        self.assertIs(result[0], rows[0])
        self.assertIs(result[1], rows[1])
        self.assertIs(result[2], rows[3])

    def test_interleaved_repos_keep_order_and_per_repo_cap(self) -> None:
        rows = [
            {"repo": "a", "id": 1},
            {"repo": "b", "id": 2},
            {"repo": "a", "id": 3},
            {"repo": "b", "id": 4},
            {"repo": "a", "id": 5},
        ]
        one = cap_rows(rows, 1)
        self.assertEqual(one, [rows[0], rows[1]])
        two = cap_rows(rows, 2)
        self.assertEqual(two, [rows[0], rows[1], rows[2], rows[3]])

    def test_maximum_of_one_keeps_first_row_per_repo(self) -> None:
        rows = [
            {"repo": "acme/app", "id": 1},
            {"repo": "acme/app", "id": 2},
        ]
        self.assertEqual(cap_rows(rows, 1), [rows[0]])

    def test_rejects_non_int_maximum(self) -> None:
        rows = ["not-a-dict"]
        for maximum in ("2", 1.5, None):
            with self.subTest(maximum=maximum):
                with self.assertRaises(ValueError) as caught:
                    cap_rows(rows, maximum)
                self.assertNotIn("row", str(caught.exception))

    def test_rejects_bool_maximum(self) -> None:
        for maximum in (True, False):
            with self.subTest(maximum=maximum):
                with self.assertRaises(ValueError):
                    cap_rows(_UnreadRows([{"repo": "acme/app"}]), maximum)

    def test_rejects_maximum_below_one(self) -> None:
        for maximum in (0, -1):
            with self.subTest(maximum=maximum):
                with self.assertRaises(ValueError):
                    cap_rows(_UnreadRows([{"repo": "acme/app"}]), maximum)

    def test_non_dict_row_names_index(self) -> None:
        rows = [{"repo": "acme/app"}, "nope", {"repo": "other/lib"}]
        with self.assertRaises(ValueError) as caught:
            cap_rows(rows, 2)
        self.assertIn("1", str(caught.exception))

    def test_empty_repo_names_index(self) -> None:
        rows = [{"repo": "acme/app"}, {"repo": ""}]
        with self.assertRaises(ValueError) as caught:
            cap_rows(rows, 2)
        self.assertIn("1", str(caught.exception))

    def test_missing_repo_names_index(self) -> None:
        rows = [{"repo": "acme/app"}, {}]
        with self.assertRaises(ValueError) as caught:
            cap_rows(rows, 2)
        self.assertIn("1", str(caught.exception))

    def test_non_string_repo_names_index(self) -> None:
        rows = [{"repo": "acme/app"}, {"repo": 3}]
        with self.assertRaises(ValueError) as caught:
            cap_rows(rows, 2)
        self.assertIn("1", str(caught.exception))

    def test_later_bad_row_names_its_own_index(self) -> None:
        rows = [{"repo": "acme/app"}, {"repo": "other/lib"}, None]
        with self.assertRaises(ValueError) as caught:
            cap_rows(rows, 2)
        self.assertIn("2", str(caught.exception))

    def test_empty_input_returns_empty(self) -> None:
        self.assertEqual(cap_rows([], 1), [])

    def test_whitespace_repo_is_kept(self) -> None:
        rows = [{"repo": " "}]
        self.assertEqual(cap_rows(rows, 1), rows)

    def test_bad_row_past_the_cap_still_names_its_index(self) -> None:
        rows = [{"repo": "acme/app"}, {"repo": "acme/app"}, {"repo": ""}]
        with self.assertRaises(ValueError) as caught:
            cap_rows(rows, 1)
        self.assertIn("2", str(caught.exception))
