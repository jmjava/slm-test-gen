"""A training candidate's files are named under its candidate directory."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.candidate_layout import candidate_files


class _JoinRoot:
    """A non-Path stand-in whose division would mean a path was built."""

    def __truediv__(self, other: object) -> object:
        raise AssertionError("path was built")


class CandidateLayoutTest(unittest.TestCase):
    def test_caller_files_stay_under_temp_candidate_without_writing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            before = set(root.iterdir())
            candidate_json, answer_txt = candidate_files(root, "caller-1")
            directory = root / "caller-1"
            known_good = directory / "known_good"
            self.assertEqual(candidate_json, directory / "candidate.json")
            self.assertEqual(candidate_json.parent, directory)
            self.assertEqual(candidate_json.name, "candidate.json")
            self.assertEqual(answer_txt, known_good / "answer.txt")
            self.assertEqual(answer_txt.parent, known_good)
            self.assertEqual(answer_txt.parent.name, "known_good")
            self.assertEqual(answer_txt.name, "answer.txt")
            self.assertFalse(candidate_json.exists())
            self.assertFalse(answer_txt.exists())
            self.assertFalse(directory.exists())
            self.assertEqual(set(root.iterdir()), before)

    def test_unsafe_name_raises_before_either_path_is_built(self) -> None:
        root = _JoinRoot()
        for name in (
            "../escape",
            "a/b",
            "a\\b",
            "..",
            ".",
            "",
            " ",
            "caller\n1",
            "caller\r1",
            "caller\x00",
            None,
            1,
        ):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    candidate_files(root, name)


if __name__ == "__main__":
    unittest.main()
