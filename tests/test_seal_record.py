"""Seal export records. Successful writes use a temporary directory."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen import seal_record
from slm_test_gen.seal_record import CHECKER, PUBLISHED, build_record, checker_hash, tool_dirty, write_seal

HEX = "a" * 40
OTHER = "b" * 40


def _ready() -> dict:
    record = build_record(HEX, [{"path": "embabel", "commit": OTHER}], "sha256:model")
    record["behavior_test"] = "configured"
    record["untrained_score"] = {"passed": 0}
    return record


class SealRecordTest(unittest.TestCase):
    def test_build_record_names_the_checker(self) -> None:
        record = build_record(HEX, [{"path": "embabel", "commit": OTHER}], "sha256:model")
        self.assertEqual(
            set(record),
            {
                "tool_commit",
                "upstream_commits",
                "model_digest",
                "checker",
                "checker_hash",
                "tool_dirty",
            },
        )
        self.assertEqual(record["checker"], CHECKER)
        self.assertEqual(record["checker"], "python -m slm_test_gen.judge")
        self.assertEqual(record["checker_hash"], checker_hash())
        self.assertEqual(len(record["checker_hash"]), 64)
        self.assertIs(type(record["tool_dirty"]), bool)

    def test_checker_hash_includes_grammar_versions(self) -> None:
        first = checker_hash()
        self.assertEqual(first, checker_hash())

        def zero(_package: str) -> str:
            return "0"

        with patch("importlib.metadata.version", zero):
            self.assertNotEqual(checker_hash(), first)

    def test_tool_dirty_reads_porcelain(self) -> None:
        with patch("subprocess.run") as run:
            run.return_value = subprocess.CompletedProcess(
                args=[], returncode=0, stdout=" M src/x.py\n", stderr=""
            )
            self.assertTrue(tool_dirty())
            run.return_value = subprocess.CompletedProcess(
                args=[], returncode=0, stdout="", stderr=""
            )
            self.assertFalse(tool_dirty())
            run.return_value = subprocess.CompletedProcess(
                args=[], returncode=0, stdout="\n", stderr=""
            )
            self.assertFalse(tool_dirty())
            args, kwargs = run.call_args
        self.assertEqual(args[0], ["git", "status", "--porcelain"])
        self.assertEqual(kwargs["cwd"], ROOT)

    def test_complete_record_writes_tempfile(self) -> None:
        with patch("slm_test_gen.seal_record.tool_dirty", return_value=False):
            with tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp) / "nested" / "seal.json"
                record = _ready()
                record["upstream_commits"][0]["dirty"] = False
                write_seal(record, dest)
                loaded = json.loads(dest.read_text(encoding="utf-8"))
                again = Path(tmp) / "nested" / "seal.json"
                with self.assertRaises(FileExistsError):
                    write_seal(record, again)
                self.assertEqual(again.read_text(encoding="utf-8"), dest.read_text(encoding="utf-8"))
        self.assertEqual(loaded["checker"], "python -m slm_test_gen.judge")
        self.assertEqual(loaded["checker_hash"], checker_hash())
        self.assertIs(loaded["tool_dirty"], False)
        self.assertIs(loaded["upstream_commits"][0]["dirty"], False)
        self.assertEqual(loaded["behavior_test"], "configured")
        self.assertEqual(loaded["untrained_score"]["passed"], 0)
        self.assertEqual(loaded["tool_commit"], HEX)
        self.assertEqual(loaded["upstream_commits"][0]["commit"], OTHER)

    def test_existing_destination_raises(self) -> None:
        with patch("slm_test_gen.seal_record.tool_dirty", return_value=False):
            with tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp) / "seal.json"
                dest.write_text("old\n", encoding="utf-8")
                with self.assertRaises(FileExistsError):
                    write_seal(_ready(), dest)
                self.assertEqual(dest.read_text(encoding="utf-8"), "old\n")

    def test_rejects_incomplete_records_without_writing(self) -> None:
        cases = []
        short = _ready()
        short["tool_commit"] = "abc"
        cases.append(short)
        empty = _ready()
        empty["upstream_commits"] = []
        cases.append(empty)
        bad_hex = _ready()
        bad_hex["upstream_commits"] = [{"path": "embabel", "commit": "not-a-sha"}]
        cases.append(bad_hex)
        missing_path = _ready()
        missing_path["upstream_commits"] = [{"commit": OTHER}]
        cases.append(missing_path)
        dirty_upstream = _ready()
        dirty_upstream["upstream_commits"] = [{"path": "embabel", "commit": OTHER, "dirty": True}]
        cases.append(dirty_upstream)
        blank = _ready()
        blank["model_digest"] = "   "
        cases.append(blank)
        wrong_checker = _ready()
        wrong_checker["checker"] = "other"
        cases.append(wrong_checker)
        bad_hash = _ready()
        bad_hash["checker_hash"] = "0" * 64
        cases.append(bad_hash)
        unconfigured = _ready()
        unconfigured["behavior_test"] = "not_configured"
        cases.append(unconfigured)
        missing_behavior = _ready()
        del missing_behavior["behavior_test"]
        cases.append(missing_behavior)
        text_score = _ready()
        text_score["untrained_score"] = "0"
        cases.append(text_score)
        flag = _ready()
        flag["untrained_score"] = {"ok": True}
        cases.append(flag)
        with patch("slm_test_gen.seal_record.tool_dirty", return_value=False):
            with tempfile.TemporaryDirectory() as tmp:
                for record in cases:
                    record["tool_dirty"] = False
                    dest = Path(tmp) / "seal.json"
                    with self.assertRaises(ValueError):
                        write_seal(record, dest)
                    self.assertFalse(dest.exists())

    def test_refuses_tool_dirty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "seal.json"
            with patch("slm_test_gen.seal_record.tool_dirty", return_value=True):
                record = _ready()
                with self.assertRaisesRegex(ValueError, "tool_dirty"):
                    write_seal(record, dest)
                self.assertFalse(dest.exists())
            with patch("slm_test_gen.seal_record.tool_dirty", return_value=False):
                record = _ready()
                record["tool_dirty"] = True
                with self.assertRaisesRegex(ValueError, "tool_dirty"):
                    write_seal(record, dest)
                self.assertFalse(dest.exists())

    def test_refuses_published_path_without_writing(self) -> None:
        def boom(*_args, **_kwargs):
            raise AssertionError("published seal write")

        with (
            patch("slm_test_gen.seal_record.tool_dirty", return_value=False),
            patch("os.open", boom),
            patch("os.mkdir", boom),
            patch("os.makedirs", boom),
        ):
            record = _ready()
            with self.assertRaises(ValueError):
                write_seal(record, PUBLISHED)
            with self.assertRaises(ValueError):
                write_seal(
                    record,
                    "/run/media/ubuntu/Shared/github/qwen3-coder-paper/exam/../exam/seal.json",
                )
            with self.assertRaises(ValueError):
                write_seal(
                    record,
                    "/run/media/ubuntu/Shared/github/qwen3-coder-paper/exam/other.json",
                )
            with self.assertRaises(ValueError):
                write_seal(record, "/run/media/ubuntu/Shared/github/qwen3-coder-paper/exam")

    def test_symlink_into_a_temp_protected_dir_is_refused(self) -> None:
        def boom(*_args, **_kwargs):
            raise AssertionError("protected seal write")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            protected = root / "exam"
            protected.mkdir()
            outside = root / "outside"
            outside.mkdir()
            target = protected / "seal.json"
            target.write_text("keep\n", encoding="utf-8")
            link = outside / "seal.json"
            link.symlink_to(target)
            alias = outside / "exam-link"
            alias.symlink_to(protected, target_is_directory=True)
            clean = root / "clean"
            clean.mkdir()
            allowed = outside / "clean-link"
            allowed.symlink_to(clean, target_is_directory=True)
            with (
                patch.object(seal_record, "PUBLISHED_EXAM", str(protected)),
                patch("slm_test_gen.seal_record.tool_dirty", return_value=False),
            ):
                record = _ready()
                with patch("os.open", boom):
                    with self.assertRaises(ValueError):
                        write_seal(record, link)
                    with self.assertRaises(ValueError):
                        write_seal(record, alias / "fresh.json")
                self.assertEqual(target.read_text(encoding="utf-8"), "keep\n")
                self.assertFalse((protected / "fresh.json").exists())
                dest = allowed / "seal.json"
                write_seal(record, dest)
                self.assertTrue(dest.is_file())
                self.assertFalse(dest.is_symlink())
