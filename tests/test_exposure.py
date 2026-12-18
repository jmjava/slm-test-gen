"""Pretraining overlap is recorded. A missing corpus stays not_configured."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen import exposure
from slm_test_gen.exposure import corpus_sha256, manifest_pretraining_overlap, pretraining_overlap
from slm_test_gen.split import build_manifest

SHARED = " ".join(f"token{index}" for index in range(10))
OTHER = " ".join(f"other{index}" for index in range(10))

JAVA = """\
public class Client {
    public void run() {
        return;
    }
}
"""


class ExposureTest(unittest.TestCase):
    def test_ten_shared_tokens_produce_one_pair(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp)
            (corpus / "overlap.txt").write_text(SHARED + "\n", encoding="utf-8")
            pairs = pretraining_overlap([("exam.java", SHARED)], corpus)
            self.assertEqual(pairs, [{"exam": "exam.java", "corpus_file": "overlap.txt"}])

    def test_texts_that_share_nothing_produce_no_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp)
            (corpus / "other.txt").write_text(OTHER + "\n", encoding="utf-8")
            self.assertEqual(pretraining_overlap([("exam.java", SHARED)], corpus), [])

    def test_missing_corpus_is_not_zero_overlap(self) -> None:
        concepts = [{"label": "Wide", "score": 4, "used_by": ["a/A.java", "a/B.java"]}]
        missing = Path(tempfile.gettempdir()) / "slm-test-gen-missing-pretraining-corpus"
        self.assertFalse(missing.exists())
        self.assertEqual(pretraining_overlap([("exam.java", SHARED)], None), [])
        self.assertEqual(pretraining_overlap([("exam.java", SHARED)], missing), [])
        bare = build_manifest(concepts)
        self.assertEqual(bare["pretraining_overlap"], "not_configured")
        self.assertEqual(bare["behavior_test"], "not_configured")
        self.assertEqual(build_manifest(concepts, corpus=missing)["pretraining_overlap"], "not_configured")

    def test_manifest_records_a_temp_corpus_pair(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            java = root / "alpha" / "src" / "Client.java"
            exam = root / "alpha" / "src" / "Exam.java"
            train = root / "alpha" / "src" / "Train.java"
            java.parent.mkdir(parents=True)
            java.write_text(JAVA, encoding="utf-8")
            exam.write_text("public class Exam {\n" + SHARED + "\n}\n", encoding="utf-8")
            train.write_text("public class Train {\n" + OTHER + "\n}\n", encoding="utf-8")
            corpus = root / "corpus"
            corpus.mkdir()
            (corpus / "pretrain.txt").write_text(SHARED + "\n", encoding="utf-8")
            manifest = build_manifest(
                [{
                    "label": "Client",
                    "source": "alpha",
                    "source_file": "src/Client.java",
                    "source_location": "L1",
                    "score": 2,
                    "used_by": ["alpha/src/Exam.java", "alpha/src/Train.java"],
                }],
                sources=root,
                corpus=corpus,
            )
            overlap = manifest["pretraining_overlap"]
            self.assertEqual(
                overlap["pairs"],
                [{"exam": "alpha/src/Exam.java", "corpus_file": "pretrain.txt"}],
            )
            self.assertEqual(overlap["corpus_root"], os.path.realpath(corpus))
            self.assertEqual(overlap["corpus_sha256"], corpus_sha256(corpus))
            self.assertEqual(len(overlap["corpus_sha256"]), 64)
            self.assertEqual(manifest["behavior_test"], "not_configured")

    def test_a_large_file_and_a_git_file_are_not_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp)
            huge = corpus / "huge.txt"
            huge.write_text(SHARED + "\n", encoding="utf-8")
            os.truncate(huge, 1_000_001)
            git = corpus / ".git"
            git.mkdir()
            (git / "object.txt").write_text(SHARED + "\n", encoding="utf-8")
            (corpus / "small.txt").write_text(OTHER + "\n", encoding="utf-8")
            self.assertGreater(huge.stat().st_size, 1_000_000)
            self.assertEqual(pretraining_overlap([("exam.java", SHARED)], corpus), [])

    def test_corpus_sha256_uses_sorted_paths_and_sizes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp)
            small = corpus / "a.txt"
            small.write_text("alpha", encoding="utf-8")
            first = corpus_sha256(corpus)
            small.write_text("beta!", encoding="utf-8")
            self.assertEqual(corpus_sha256(corpus), first)
            small.write_text("longer", encoding="utf-8")
            grown = corpus_sha256(corpus)
            self.assertNotEqual(grown, first)
            git = corpus / ".git"
            git.mkdir()
            (git / "object.txt").write_text(SHARED + "\n", encoding="utf-8")
            self.assertEqual(corpus_sha256(corpus), grown)
            huge = corpus / "huge.txt"
            huge.write_bytes((SHARED + "\n").encode("utf-8") * 100_000)
            self.assertGreater(huge.stat().st_size, 1_000_000)
            self.assertNotEqual(corpus_sha256(corpus), grown)
            self.assertEqual(pretraining_overlap([("exam.java", SHARED)], corpus), [])
        with tempfile.TemporaryDirectory() as left_dir, tempfile.TemporaryDirectory() as right_dir:
            left = Path(left_dir)
            right = Path(right_dir)
            (left / "b.txt").write_text("zz", encoding="utf-8")
            (left / "a.txt").write_text("yy", encoding="utf-8")
            (right / "a.txt").write_text("YY", encoding="utf-8")
            (right / "b.txt").write_text("ZZ", encoding="utf-8")
            self.assertEqual(corpus_sha256(left), corpus_sha256(right))

    def test_only_the_published_exam_blocks_a_measurement(self) -> None:
        embabel = Path("/run/media/ubuntu/Shared/github/embabel/embabel-agent")
        drivine = Path("/run/media/ubuntu/Shared/github/liberation-data/drivine")
        self.assertFalse(exposure._inside_published_exam(embabel))
        self.assertFalse(exposure._inside_published_exam(drivine))
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp)
            (corpus / "note.txt").write_text("hello\n", encoding="utf-8")
            measured = manifest_pretraining_overlap([], embabel, corpus)
            self.assertEqual(measured["pairs"], [])
            self.assertEqual(measured["corpus_root"], os.path.realpath(corpus))
            self.assertEqual(measured["corpus_sha256"], corpus_sha256(corpus))

    def test_symlink_to_the_exam_stays_not_configured(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            protected = root / "exam"
            protected.mkdir()
            (protected / "leak.txt").write_text(SHARED + "\n", encoding="utf-8")
            link = root / "exam-link"
            link.symlink_to(protected, target_is_directory=True)
            sources = root / "sources"
            java = sources / "src" / "Exam.java"
            java.parent.mkdir(parents=True)
            java.write_text(SHARED + "\n", encoding="utf-8")
            corpus = root / "corpus"
            corpus.mkdir()
            (corpus / "pretrain.txt").write_text(SHARED + "\n", encoding="utf-8")
            with patch.object(exposure, "PUBLISHED_EXAM", str(protected)):
                self.assertEqual(manifest_pretraining_overlap(["src/Exam.java"], sources, link), "not_configured")
                self.assertEqual(pretraining_overlap([("src/Exam.java", SHARED)], link), [])
                self.assertEqual(
                    manifest_pretraining_overlap(["src/Exam.java"], protected, corpus),
                    "not_configured",
                )
                measured = manifest_pretraining_overlap(["src/Exam.java"], sources, corpus)
            self.assertEqual(measured["pairs"], [{"exam": "src/Exam.java", "corpus_file": "pretrain.txt"}])
            self.assertEqual(measured["corpus_root"], os.path.realpath(corpus))
