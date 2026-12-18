"""A screened caller is written as one training candidate."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.candidate_layout import candidate_files
from slm_test_gen.candidate_write import write_candidate
from slm_test_gen.spider.screen import screen_caller

PAYLOAD = {"split": "training"}
SOURCE = "class A {}"
PRIVATE_KEY_BODY = "NOTAREALKEYBODY"


class _JoinRoot:
    """A non-Path stand-in whose division would mean a path was built."""

    def __truediv__(self, other: object) -> object:
        raise AssertionError("path was built")


class CandidateWriteTest(unittest.TestCase):
    def test_writes_screened_candidate_under_temp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seen: list[tuple[object, object]] = []
            real_files = candidate_files

            def _files(candidate_root: Path, name: str) -> tuple[Path, Path]:
                seen.append((candidate_root, name))
                return real_files(candidate_root, name)

            with patch(
                "slm_test_gen.candidate_write.candidate_files",
                side_effect=_files,
            ):
                write_candidate(root, "caller-1", PAYLOAD, SOURCE)
            candidate_json, answer_txt = candidate_files(root, "caller-1")
            self.assertEqual(seen, [(root, "caller-1")])
            self.assertEqual(
                json.loads(candidate_json.read_text(encoding="utf-8")),
                PAYLOAD,
            )
            self.assertEqual(answer_txt.read_text(encoding="utf-8"), SOURCE)
            self.assertEqual(candidate_json.name, "candidate.json")
            self.assertEqual(answer_txt, candidate_json.parent / "known_good" / "answer.txt")
            written = {
                path.relative_to(root).as_posix()
                for path in root.rglob("*")
                if path.is_file()
            }
            self.assertEqual(
                written,
                {"caller-1/candidate.json", "caller-1/known_good/answer.txt"},
            )
            self.assertEqual(list(root.rglob("usage-train.jsonl")), [])
            self.assertEqual(list(root.rglob("*.jsonl")), [])

    def test_private_key_line_raises_and_leaves_no_directory(self) -> None:
        text = (
            "-----BEGIN PRIVATE KEY-----\n"
            f"{PRIVATE_KEY_BODY}\n"
            "-----END PRIVATE KEY-----\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            before = set(root.iterdir())
            with self.assertRaises(ValueError) as caught:
                write_candidate(root, "caller-1", PAYLOAD, text)
            self.assertEqual(str(caught.exception), "private_key")
            self.assertNotIn(PRIVATE_KEY_BODY, str(caught.exception))
            self.assertNotIn("BEGIN", str(caught.exception))
            self.assertEqual(set(root.iterdir()), before)
            self.assertFalse((root / "caller-1").exists())
            self.assertEqual(list(root.rglob("*")), [])
            self.assertEqual(list(root.rglob("usage-train.jsonl")), [])

    def test_unsafe_name_raises_and_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            before = set(root.iterdir())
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
                        write_candidate(root, name, PAYLOAD, SOURCE)
            self.assertEqual(set(root.iterdir()), before)
            self.assertEqual(list(root.rglob("*")), [])
            self.assertEqual(list(root.rglob("usage-train.jsonl")), [])

    def test_unsafe_name_raises_before_a_path_is_built(self) -> None:
        root = _JoinRoot()
        with self.assertRaises(ValueError):
            write_candidate(root, "../escape", PAYLOAD, SOURCE)

    def test_screen_caller_runs_before_either_file_is_created(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def _screen(text: str) -> str:
                candidate_json, answer_txt = candidate_files(root, "caller-1")
                self.assertFalse(candidate_json.exists())
                self.assertFalse(answer_txt.exists())
                self.assertFalse((root / "caller-1").exists())
                self.assertEqual(list(root.iterdir()), [])
                return screen_caller(text)

            with patch(
                "slm_test_gen.candidate_write.screen_caller",
                side_effect=_screen,
            ) as screened:
                write_candidate(root, "caller-1", PAYLOAD, SOURCE)
            screened.assert_called_once_with(SOURCE)
            candidate_json, answer_txt = candidate_files(root, "caller-1")
            self.assertTrue(candidate_json.is_file())
            self.assertTrue(answer_txt.is_file())
            self.assertEqual(answer_txt.read_text(encoding="utf-8"), SOURCE)
            self.assertEqual(list(root.rglob("usage-train.jsonl")), [])

    def test_screen_rejection_leaves_no_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch(
                "slm_test_gen.candidate_write.screen_caller",
                side_effect=ValueError("private_key"),
            ):
                with self.assertRaises(ValueError) as caught:
                    write_candidate(root, "caller-1", PAYLOAD, SOURCE)
            self.assertEqual(str(caught.exception), "private_key")
            self.assertFalse((root / "caller-1").exists())
            self.assertEqual(list(root.rglob("*")), [])
            self.assertEqual(list(root.rglob("usage-train.jsonl")), [])

    def test_payload_must_be_a_dict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for payload in (None, "training", ["split"], 1, SOURCE):
                with self.subTest(payload=payload):
                    with self.assertRaises(ValueError) as caught:
                        write_candidate(root, "caller-1", payload, SOURCE)
                    self.assertEqual(str(caught.exception), "payload must be a dict")
            self.assertEqual(list(root.iterdir()), [])
            self.assertEqual(list(root.rglob("usage-train.jsonl")), [])

    def test_module_calls_candidate_files_and_screen_caller(self) -> None:
        source = (ROOT / "src" / "slm_test_gen" / "candidate_write.py").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            "from slm_test_gen.candidate_layout import candidate_files",
            source,
        )
        self.assertIn(
            "from slm_test_gen.spider.screen import screen_caller",
            source,
        )
        self.assertIn("candidate_files(", source)
        self.assertIn("screen_caller(", source)
        self.assertNotIn("subprocess", source)
        self.assertNotIn("usage-train.jsonl", source.split("def write_candidate", 1)[1])


if __name__ == "__main__":
    unittest.main()
