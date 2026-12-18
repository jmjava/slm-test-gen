"""A fork, a mirror, or a named repository is rejected before download."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.repo_exclude import EXCLUDED_REPOS, reject_search_hit


class RepoExcludeTest(unittest.TestCase):
    def test_allowed_repository_is_returned_unchanged(self) -> None:
        self.assertEqual(reject_search_hit("acme/app", False, ""), "acme/app")
        self.assertEqual(reject_search_hit("acme/app", False, None), "acme/app")

    def test_non_string_name_raises(self) -> None:
        with self.assertRaises(ValueError):
            reject_search_hit(None, False, "")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            reject_search_hit(1, False, "")  # type: ignore[arg-type]

    def test_fork_raises(self) -> None:
        with self.assertRaises(ValueError):
            reject_search_hit("acme/app", True, "")

    def test_non_empty_mirror_raises(self) -> None:
        with self.assertRaises(ValueError):
            reject_search_hit("acme/app", False, "https://example.com/mirror.git")

    def test_excluded_names_raise(self) -> None:
        for name in (
            "jmjava/embabel-slm",
            "jmjava/embabel-v1-learning",
            "jmjava/drivine-slm",
        ):
            with self.assertRaises(ValueError):
                reject_search_hit(name, False, "")

    def test_near_name_is_returned_unchanged(self) -> None:
        self.assertEqual(
            reject_search_hit("jmjava/embabel-slm-extra", False, ""),
            "jmjava/embabel-slm-extra",
        )

    def test_excluded_repos_are_the_three_exact_names(self) -> None:
        self.assertEqual(
            EXCLUDED_REPOS,
            frozenset({
                "jmjava/embabel-slm",
                "jmjava/embabel-v1-learning",
                "jmjava/drivine-slm",
            }),
        )
