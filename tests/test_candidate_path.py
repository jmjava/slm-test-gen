"""A training candidate directory stays inside its output root."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.candidate_path import candidate_dir


class _JoinRoot:
    """A non-Path stand-in whose division would mean the path was joined."""

    def __truediv__(self, other: object) -> object:
        raise AssertionError("path was joined")


class CandidatePathTest(unittest.TestCase):
    def test_candidate_stays_under_temp_root_without_writing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            before = set(root.iterdir())
            result = candidate_dir(root, "acme-widget")
            self.assertEqual(result, root / "acme-widget")
            self.assertEqual(result.parent, root)
            self.assertEqual(result.name, "acme-widget")
            self.assertFalse(result.exists())
            self.assertEqual(set(root.iterdir()), before)

    def test_embedded_dot_dot_is_one_segment_and_is_not_written(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("foo..bar", "...", "acme widget", ".foo", "foo."):
                with self.subTest(name=name):
                    result = candidate_dir(root, name)
                    self.assertEqual(result, root / name)
                    self.assertEqual(result.parent, root)
                    self.assertFalse(result.exists())

    def test_non_string_name_raises_before_join(self) -> None:
        root = _JoinRoot()
        for name in (None, 1, b"acme", ["acme"], True, Path("acme")):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    candidate_dir(root, name)

    def test_blank_name_raises_before_join(self) -> None:
        root = _JoinRoot()
        for name in ("", " ", "\t", " \t "):
            with self.subTest(name=repr(name)):
                with self.assertRaises(ValueError):
                    candidate_dir(root, name)

    def test_newline_carriage_return_and_nul_raise_before_join(self) -> None:
        root = _JoinRoot()
        for name in (
            "acme\nwidget",
            "\n",
            "acme\rwidget",
            "\r",
            "acme\x00widget",
            "\x00",
        ):
            with self.subTest(name=repr(name)):
                with self.assertRaises(ValueError):
                    candidate_dir(root, name)

    def test_slash_backslash_and_dot_dot_raise_before_join(self) -> None:
        root = _JoinRoot()
        for name in (
            "a/b",
            "/etc/passwd",
            "foo/",
            "foo/../bar",
            "foo/..",
            "../foo",
            "..",
            ".",
            "a\\b",
            "a\\..\\b",
            "\\\\server\\share",
        ):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    candidate_dir(root, name)

    def test_non_path_root_raises_before_join(self) -> None:
        for root in (_JoinRoot(), "out", PurePosixPath("out"), None):
            with self.subTest(root=type(root).__name__):
                with self.assertRaises(ValueError):
                    candidate_dir(root, "acme-widget")


if __name__ == "__main__":
    unittest.main()
