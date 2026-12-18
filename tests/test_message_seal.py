"""Seal a messages file with the SHA-256 of its bytes."""

from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path, PurePath
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.message_seal import seal_messages

EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


class MessageSealTest(unittest.TestCase):
    def test_temp_file_digest_matches_bytes(self) -> None:
        payload = b"alpha\xff\nbeta"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            path.write_bytes(payload)
            digest = seal_messages(path)
            self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(digest, hashlib.sha256(payload).hexdigest())
            self.assertEqual(len(digest), 64)
            self.assertEqual(digest, digest.lower())
            self.assertNotEqual(digest, digest.upper())
            empty = Path(tmp) / "empty.jsonl"
            empty.write_bytes(b"")
            self.assertEqual(seal_messages(empty), EMPTY_SHA256)
            self.assertEqual(path.read_bytes(), payload)

    def test_parent_named_usage_train_still_seals(self) -> None:
        payload = b"ok"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "usage-train.jsonl" / "rows.jsonl"
            path.parent.mkdir()
            path.write_bytes(payload)
            self.assertEqual(seal_messages(path), hashlib.sha256(payload).hexdigest())

    def test_non_path_raises_before_open(self) -> None:
        cases = ("rows.jsonl", None, 1, b"rows.jsonl", PurePath("rows.jsonl"))
        with patch("builtins.open", side_effect=AssertionError("opened")):
            for path in cases:
                with self.subTest(path=type(path).__name__):
                    with self.assertRaises(ValueError) as caught:
                        seal_messages(path)
                    self.assertEqual(str(caught.exception), "path must be a pathlib.Path")

    def test_usage_train_name_raises_before_open(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "usage-train.jsonl"
            nested = Path(tmp) / "nested" / "usage-train.jsonl"
            path.write_bytes(b"do-not-read")
            with patch("builtins.open", side_effect=AssertionError("opened")):
                for candidate in (path, nested):
                    with self.subTest(path=candidate.name):
                        with self.assertRaises(ValueError) as caught:
                            seal_messages(candidate)
                        self.assertEqual(
                            str(caught.exception),
                            "path name must not be usage-train.jsonl",
                        )
            self.assertEqual(path.read_bytes(), b"do-not-read")
            self.assertFalse(nested.exists())

    def test_casefolded_usage_train_name_raises_before_open(self) -> None:
        names = ("Usage-Train.JSONL", "USAGE-TRAIN.jsonl", "usage-Train.Jsonl")
        with tempfile.TemporaryDirectory() as tmp:
            with patch("builtins.open", side_effect=AssertionError("opened")):
                for name in names:
                    path = Path(tmp) / name
                    nested = Path(tmp) / "nested" / name
                    with self.subTest(name=name):
                        for candidate in (path, nested):
                            with self.assertRaises(ValueError) as caught:
                                seal_messages(candidate)
                            self.assertEqual(
                                str(caught.exception),
                                "path name must not be usage-train.jsonl",
                            )
                    self.assertFalse(path.exists())
                    self.assertFalse(nested.exists())

    def test_symlink_raises_before_bytes_are_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "rows.jsonl"
            link = root / "link.jsonl"
            broken = root / "broken.jsonl"
            target.write_bytes(b"kept")
            link.symlink_to(target)
            broken.symlink_to(root / "missing.jsonl")
            with patch("builtins.open", side_effect=AssertionError("opened")):
                for candidate in (link, broken):
                    with self.subTest(path=candidate.name):
                        with self.assertRaises(ValueError) as caught:
                            seal_messages(candidate)
                        self.assertEqual(str(caught.exception), "path must not be a symlink")
            self.assertEqual(target.read_bytes(), b"kept")
            self.assertTrue(link.is_symlink())
            self.assertTrue(broken.is_symlink())

    def test_directory_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with patch("builtins.open", side_effect=AssertionError("opened")):
                with self.assertRaises(ValueError) as caught:
                    seal_messages(path)
                self.assertEqual(str(caught.exception), "path must be a regular file")
            self.assertTrue(path.is_dir())

    def test_missing_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "missing.jsonl"
            with patch("builtins.open", side_effect=AssertionError("opened")):
                with self.assertRaises(ValueError) as caught:
                    seal_messages(path)
                self.assertEqual(str(caught.exception), "path must be a regular file")
            self.assertFalse(path.exists())

    def test_module_does_not_import_torch(self) -> None:
        source = (ROOT / "src" / "slm_test_gen" / "message_seal.py").read_text(encoding="utf-8")
        self.assertNotIn("import torch", source)
        self.assertNotIn("subprocess", source)
        self.assertIn("import hashlib", source)


if __name__ == "__main__":
    unittest.main()
