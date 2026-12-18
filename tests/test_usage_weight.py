"""Inverse-frequency weights for rows that share a repository."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.usage_weight import weight_rows


class UsageWeightTest(unittest.TestCase):
    def test_three_from_one_repo_share_one_third_and_other_is_one(self) -> None:
        rows = [
            {"repo": "acme/app", "id": 1},
            {"repo": "acme/app", "id": 2},
            {"repo": "acme/app", "id": 3},
            {"repo": "other/lib", "id": 4},
        ]
        original = [dict(row) for row in rows]
        result = weight_rows(rows)

        self.assertEqual(len(result), 4)
        self.assertIsNot(result, rows)
        for index, row in enumerate(rows):
            self.assertIs(row, rows[index])
            self.assertEqual(row, original[index])
            self.assertNotIn("weight", row)
            self.assertIsNot(result[index], row)
            self.assertEqual(result[index]["repo"], row["repo"])
            self.assertEqual(result[index]["id"], row["id"])

        self.assertEqual(result[0]["weight"], 1 / 3)
        self.assertEqual(result[1]["weight"], 1 / 3)
        self.assertEqual(result[2]["weight"], 1 / 3)
        self.assertEqual(result[3]["weight"], 1.0)
        self.assertEqual(
            [item["repo"] for item in result],
            ["acme/app", "acme/app", "acme/app", "other/lib"],
        )

    def test_interleaved_repos_keep_order(self) -> None:
        rows = [
            {"repo": "a", "id": 1},
            {"repo": "b", "id": 2},
            {"repo": "a", "id": 3},
            {"repo": "b", "id": 4},
        ]
        result = weight_rows(rows)
        self.assertEqual([item["id"] for item in result], [1, 2, 3, 4])
        self.assertEqual([item["weight"] for item in result], [0.5, 0.5, 0.5, 0.5])
        for row in rows:
            self.assertNotIn("weight", row)

    def test_single_row_weighs_one(self) -> None:
        rows = [{"repo": "other/lib", "id": 1}]
        result = weight_rows(rows)
        self.assertEqual(result, [{"repo": "other/lib", "id": 1, "weight": 1.0}])
        self.assertIsNot(result[0], rows[0])
        self.assertEqual(rows[0], {"repo": "other/lib", "id": 1})

    def test_empty_input_returns_empty(self) -> None:
        rows: list[dict] = []
        result = weight_rows(rows)
        self.assertEqual(result, [])
        self.assertIsNot(result, rows)

    def test_non_dict_row_names_index(self) -> None:
        rows = [{"repo": "acme/app"}, "nope", {"repo": "other/lib"}]
        with self.assertRaises(ValueError) as caught:
            weight_rows(rows)
        self.assertIn("1", str(caught.exception))
        self.assertNotIn("weight", rows[0])

    def test_empty_repo_names_index(self) -> None:
        rows = [{"repo": "acme/app"}, {"repo": ""}]
        with self.assertRaises(ValueError) as caught:
            weight_rows(rows)
        self.assertIn("1", str(caught.exception))
        self.assertNotIn("weight", rows[0])

    def test_missing_repo_names_index(self) -> None:
        rows = [{"repo": "acme/app"}, {}]
        with self.assertRaises(ValueError) as caught:
            weight_rows(rows)
        self.assertIn("1", str(caught.exception))

    def test_non_string_repo_names_index(self) -> None:
        rows = [{"repo": "acme/app"}, {"repo": 3}]
        with self.assertRaises(ValueError) as caught:
            weight_rows(rows)
        self.assertIn("1", str(caught.exception))

    def test_later_bad_row_names_its_own_index(self) -> None:
        rows = [{"repo": "acme/app"}, {"repo": "other/lib"}, None]
        with self.assertRaises(ValueError) as caught:
            weight_rows(rows)
        message = str(caught.exception)
        self.assertIn("2", message)
        self.assertNotIn("weight", rows[0])
        self.assertNotIn("weight", rows[1])

    def test_whitespace_repo_is_weighted(self) -> None:
        rows = [{"repo": " "}]
        result = weight_rows(rows)
        self.assertEqual(result, [{"repo": " ", "weight": 1.0}])
        self.assertEqual(rows, [{"repo": " "}])

    def test_existing_weight_on_the_input_is_left_alone(self) -> None:
        rows = [{"repo": "acme/app", "weight": 9}]
        result = weight_rows(rows)
        self.assertEqual(rows, [{"repo": "acme/app", "weight": 9}])
        self.assertEqual(result[0]["weight"], 1.0)
        self.assertIsNot(result[0], rows[0])
