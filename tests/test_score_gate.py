"""The score gate refuses a premature untrained score and does not run one."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen import score_gate
from slm_test_gen.score_gate import CHECKER, mem_available_kib, score_allowed

PUBLISHED = "/run/media/ubuntu/Shared/github/qwen3-coder-paper/exam"
EXAM_SHA = "ab" * 32


def _ready() -> dict:
    return {
        "behavior_test": "configured",
        "exam_dir": "/tmp/qwen-score-holdout",
        "model_digest": "sha256:model",
        "exam_sha256": EXAM_SHA,
        "checker": CHECKER,
    }


def _mem(kib: int) -> str:
    return f"MemTotal: 99999999 kB\nMemAvailable: {kib} kB\n"


class ScoreGateTest(unittest.TestCase):
    def test_complete_record_above_the_bar_returns_none(self) -> None:
        record = _ready()
        self.assertNotIn("untrained_score", record)
        self.assertIsNone(score_allowed(record, meminfo=_mem(56_000_000)))
        self.assertIsNone(score_allowed(record, meminfo=_mem(90_000_000)))
        upper = _ready()
        upper["exam_sha256"] = "AB" * 32
        self.assertIsNone(score_allowed(upper, meminfo=_mem(56_000_000)))

    def test_bool_is_not_a_numeric_stand_in(self) -> None:
        record = _ready()
        record["untrained_score"] = True
        self.assertIsNone(score_allowed(record, meminfo=_mem(56_000_000)))
        with self.assertRaises(ValueError):
            score_allowed(_ready(), meminfo=_mem(56_000_000), required_kib=True)
        with self.assertRaises(ValueError):
            score_allowed(_ready(), meminfo=_mem(56_000_000), required_kib=False)
        with self.assertRaises(ValueError):
            mem_available_kib("MemAvailable: True kB\n")
        with self.assertRaises(ValueError):
            score_allowed(_ready(), meminfo="MemAvailable: True kB\n", required_kib=1)
        flagged = _ready()
        flagged["exam_sha256"] = True
        with self.assertRaises(ValueError):
            score_allowed(flagged, meminfo=_mem(56_000_000))

    def test_refuses_each_blocked_record(self) -> None:
        cases = []
        unconfigured = _ready()
        unconfigured["behavior_test"] = "not_configured"
        cases.append(unconfigured)
        missing_behavior = _ready()
        del missing_behavior["behavior_test"]
        cases.append(missing_behavior)
        published = _ready()
        published["exam_dir"] = PUBLISHED
        cases.append(published)
        nested = _ready()
        nested["exam_dir"] = PUBLISHED + "/holdout/task.json"
        cases.append(nested)
        dotted = _ready()
        dotted["exam_dir"] = PUBLISHED + "/../exam"
        cases.append(dotted)
        slashed = _ready()
        slashed["exam_dir"] = PUBLISHED + "/"
        cases.append(slashed)
        blank = _ready()
        blank["model_digest"] = ""
        cases.append(blank)
        spaces = _ready()
        spaces["model_digest"] = "   "
        cases.append(spaces)
        missing_digest = _ready()
        del missing_digest["model_digest"]
        cases.append(missing_digest)
        missing_sha = _ready()
        del missing_sha["exam_sha256"]
        cases.append(missing_sha)
        short_sha = _ready()
        short_sha["exam_sha256"] = "ab"
        cases.append(short_sha)
        odd_sha = _ready()
        odd_sha["exam_sha256"] = "g" * 64
        cases.append(odd_sha)
        wrong_checker = _ready()
        wrong_checker["checker"] = "other"
        cases.append(wrong_checker)
        missing_checker = _ready()
        del missing_checker["checker"]
        cases.append(missing_checker)
        for record in cases:
            with self.subTest(record=record):
                with self.assertRaises(ValueError):
                    score_allowed(record, meminfo=_mem(90_000_000))

    def test_sibling_exam_path_is_outside_the_published_tree(self) -> None:
        record = _ready()
        record["exam_dir"] = "/run/media/ubuntu/Shared/github/qwen3-coder-paper/exam-notes"
        self.assertIsNone(score_allowed(record, meminfo=_mem(56_000_000)))

    def test_symlink_into_a_temp_protected_dir_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            protected = root / "exam"
            protected.mkdir()
            outside = root / "outside"
            outside.mkdir()
            link = outside / "exam-link"
            link.symlink_to(protected, target_is_directory=True)
            file_link = outside / "score.json"
            file_link.symlink_to(protected / "score.json")
            allowed = outside / "holdout"
            allowed.mkdir()
            allowed_link = outside / "holdout-link"
            allowed_link.symlink_to(allowed, target_is_directory=True)
            with patch.object(score_gate, "PUBLISHED_EXAM", str(protected)):
                blocked = _ready()
                blocked["exam_dir"] = str(link)
                with self.assertRaises(ValueError):
                    score_allowed(blocked, meminfo=_mem(56_000_000))
                nested = _ready()
                nested["exam_dir"] = str(link / "holdout")
                with self.assertRaises(ValueError):
                    score_allowed(nested, meminfo=_mem(56_000_000))
                via_file = _ready()
                via_file["exam_dir"] = str(file_link)
                with self.assertRaises(ValueError):
                    score_allowed(via_file, meminfo=_mem(56_000_000))
                clear = _ready()
                clear["exam_dir"] = str(allowed_link)
                self.assertIsNone(score_allowed(clear, meminfo=_mem(56_000_000)))

    def test_refuses_low_or_missing_memory(self) -> None:
        with self.assertRaises(ValueError):
            score_allowed(_ready(), meminfo=_mem(55_999_999))
        with self.assertRaises(ValueError):
            score_allowed(_ready(), meminfo="MemTotal: 99999999 kB\nMemFree: 1 kB\n")

    def test_allowed_score_does_not_open_a_file_or_process(self) -> None:
        def boom(*_args, **_kwargs):
            raise AssertionError("score gate opened a file or process")

        with (
            patch("builtins.open", boom),
            patch("subprocess.run", boom),
            patch("subprocess.Popen", boom),
        ):
            self.assertIsNone(score_allowed(_ready(), meminfo=_mem(56_000_000)))

    def test_proc_meminfo_parses_memavailable_to_int(self) -> None:
        text = Path("/proc/meminfo").read_text(encoding="utf-8")
        kib = mem_available_kib(text)
        self.assertEqual(type(kib), int)
