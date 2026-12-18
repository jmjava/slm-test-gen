"""Split, training tasks, and LoRA export after the training-pipeline review."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.cli import main
from slm_test_gen.lora import export_lora
from slm_test_gen.pack import load_candidate, load_pack
from slm_test_gen.split import (
    break_token,
    build_manifest,
    source_commits,
    training_block_list,
    write_exam_tasks,
    write_training_tasks,
)
from slm_test_gen.syntax import answer_uses


CALLER = """\
public class ExamCaller {
    public void run() {
        Client client = new Client();
        client.run();
    }
}
"""

OTHER = """\
public class Trainer {
    public void go() {
        Client made = new Client();
        int marker = 17;
        String note = "training-caller-marker";
        made.run();
    }
}
"""


class TrainingPipelineTest(unittest.TestCase):
    def test_train_concepts_keep_files_that_are_not_on_the_exam(self) -> None:
        concepts = [
            {
                "label": "Heavy",
                "score": 10,
                "source": "h",
                "source_file": "H.java",
                "used_by": ["f1.java", "f2.java", "f3.java", "f4.java"],
            },
            {
                "label": "Light",
                "score": 1,
                "source": "l",
                "source_file": "L.java",
                "used_by": ["f2.java", "f4.java"],
            },
        ]
        manifest = build_manifest(concepts, max_repeat=8)
        self.assertEqual([row["label"] for row in manifest["concepts"]], ["Heavy"])
        self.assertEqual(manifest["distinct_exam_files"], 1)
        self.assertIn("Light", [row["label"] for row in manifest["train_concepts"]])
        self.assertTrue(all(row["train_files"] for row in manifest["train_concepts"]))
        self.assertEqual(len(manifest["usage_weights"]), manifest["distinct_train_files"])
        self.assertTrue(all(weight == 8 for weight in manifest["usage_weights"].values()))
        self.assertNotIn("repeated_rows", manifest)
        self.assertNotIn("file_copies", manifest)

    def test_a_training_only_concept_is_written(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write(root / "alpha/src/Exam.java", CALLER)
            self._write(root / "alpha/src/Train.java", OTHER)
            self._write(
                root / "beta/src/UseWidget.java",
                "public class UseWidget {\n"
                "    public int go() {\n"
                "        Widget widget = new Widget();\n"
                "        int marker = 4;\n"
                "        String note = \"widget-training-caller\";\n"
                "        widget.run();\n"
                "        return marker;\n"
                "    }\n"
                "}\n",
            )
            manifest = {
                "concepts": [{
                    "label": "Client",
                    "source": "alpha",
                    "source_file": "src/Client.java",
                    "exam_files": ["alpha/src/Exam.java"],
                    "train_files": ["alpha/src/Train.java"],
                }],
                "train_concepts": [
                    {
                        "label": "Client",
                        "source": "alpha",
                        "source_file": "src/Client.java",
                        "exam_files": ["alpha/src/Exam.java"],
                        "train_files": ["alpha/src/Train.java"],
                    },
                    {
                        "label": "Widget",
                        "source": "beta",
                        "source_file": "src/Widget.java",
                        "exam_files": [],
                        "train_files": ["beta/src/UseWidget.java"],
                    },
                ],
            }
            tasks = write_training_tasks(manifest, root, root / "train", domain="notes")
            pins = [load_candidate(task).raw["source_pin"] for task in tasks]
            self.assertEqual(pins, ["alpha/src/Train.java", "beta/src/UseWidget.java"])

    def test_whitespace_duplicates_and_exam_near_copies_are_not_written(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write(root / "alpha/src/Exam.java", CALLER)
            self._write(root / "alpha/src/Train.java", OTHER)
            self._write(root / "alpha/src/TrainCopy.java", "\n\n" + OTHER.replace("\n", "\n\n"))
            renamed = CALLER.replace("ExamCaller", "Trainer")
            self._write(root / "alpha/src/Clone.java", renamed)
            manifest = {
                "concepts": [{
                    "label": "Client",
                    "source": "alpha",
                    "source_file": "src/Client.java",
                    "exam_files": ["alpha/src/Exam.java"],
                    "train_files": ["alpha/src/Train.java", "alpha/src/TrainCopy.java", "alpha/src/Clone.java"],
                }]
            }
            tasks = write_training_tasks(manifest, root, root / "train", domain="notes")
            self.assertEqual([load_candidate(task).raw["source_pin"] for task in tasks], ["alpha/src/Train.java"])
            goods = [
                (task / "known_good" / "answer.txt").read_text(encoding="utf-8")
                for task in tasks
            ]
            self.assertEqual(len(goods), len({"".join(text.split()) for text in goods}))

    def test_exam_block_list_is_the_written_training_answers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write(root / "alpha/src/Exam.java", CALLER)
            self._write(root / "alpha/src/Train.java", OTHER)
            self._write(root / "alpha/src/TrainCopy.java", "\n" + OTHER)
            manifest = {
                "concepts": [{
                    "label": "Client",
                    "source": "alpha",
                    "source_file": "src/Client.java",
                    "exam_files": ["alpha/src/Exam.java"],
                    "train_files": ["alpha/src/Train.java", "alpha/src/TrainCopy.java"],
                }]
            }
            train_dir = root / "train"
            train_tasks = write_training_tasks(manifest, root, train_dir, domain="notes")
            self.assertEqual(len(train_tasks), 1)
            planted = "plain training text without a call\n"
            self.assertFalse(answer_uses(planted, ".txt", "Client"))
            extra = train_dir / "train-9"
            (extra / "known_good").mkdir(parents=True)
            (extra / "known_good" / "answer.txt").write_text(planted, encoding="utf-8")
            (extra / "candidate.json").write_text(
                json.dumps({"topic": "Client", "discovery": {"concept": "Client"}}) + "\n",
                encoding="utf-8",
            )
            blocked = training_block_list(train_dir, "Client")
            self.assertIn(planted, blocked)
            written = (train_tasks[0] / "known_good" / "answer.txt").read_text(encoding="utf-8")
            self.assertEqual(blocked, [written, planted])
            exam_tasks = write_exam_tasks(manifest, root, root / "exam", domain="notes", train_tasks=train_dir)
            self.assertEqual(len(exam_tasks), 1)
            training = load_candidate(exam_tasks[0]).spec["checks"][0]["training"]
            self.assertEqual(training, [written, planted])

    def test_break_token_matches_a_whole_word(self) -> None:
        self.assertEqual(break_token("public void runner() { run(); }", "run"), "public void runner() { runBroken(); }")
        self.assertEqual(break_token("runner", "run"), "runnerBroken")
        self.assertNotIn("runBrokenner", break_token("runner", "run"))
        self.assertEqual(break_token("save runner", ".save()"), "saveBroken runner")

    def test_source_commits_record_dirty_repos_two_levels_down(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            one = root / "embabel" / "one"
            two = root / "liberation-data" / "two"
            direct = root / "direct"
            hidden = root / "skip" / "me" / "deep"
            for repo in (one, two, direct):
                self._commit(repo)
            self._commit(hidden)
            (one / "dirty.txt").write_text("changed\n", encoding="utf-8")
            commits = source_commits(root)
            by_path = {row["path"]: row for row in commits}
            self.assertEqual(set(by_path), {"embabel/one", "liberation-data/two", "direct"})
            self.assertTrue(by_path["embabel/one"]["dirty"])
            self.assertFalse(by_path["liberation-data/two"]["dirty"])
            self.assertFalse(by_path["direct"]["dirty"])
            self.assertEqual(len(by_path["direct"]["commit"]), 40)
            broken = root / "no-commit"
            broken.mkdir()
            subprocess.run(["git", "init"], cwd=broken, check=True, capture_output=True)
            with self.assertRaises(RuntimeError):
                source_commits(broken)

    def test_project_check_configures_only_when_every_exam_task_has_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write(
                root / "alpha/src/KeepUser.java",
                "public class KeepUser {\n"
                "    public void go() {\n"
                "        Keep made = new Keep();\n"
                "        made.run();\n"
                "    }\n"
                "}\n",
            )
            self._write(
                root / "alpha/src/SkipUser.java",
                "public class SkipUser {\n"
                "    public int go(Skip value) {\n"
                "        int marker = 3;\n"
                "        value.run();\n"
                "        return marker;\n"
                "    }\n"
                "}\n",
            )
            manifest = {
                "behavior_test": "not_configured",
                "concepts": [
                    {
                        "label": "Keep",
                        "source": "alpha",
                        "source_file": "src/Keep.java",
                        "exam_files": ["alpha/src/KeepUser.java"],
                        "train_files": [],
                    },
                    {
                        "label": "Skip",
                        "source": "alpha",
                        "source_file": "src/Skip.java",
                        "exam_files": ["alpha/src/SkipUser.java"],
                        "train_files": [],
                    },
                ],
            }

            def project_check(row: dict, rel: str) -> dict | None:
                del rel
                if row["label"] == "Skip":
                    return None
                return {
                    "type": "project_test",
                    "path": "answer.txt",
                    "argv": [sys.executable, "-c", "raise SystemExit(0)"],
                }

            tasks = write_exam_tasks(manifest, root, root / "exam", domain="notes", project_check=project_check)
            by_topic = {load_candidate(task).topic: load_candidate(task) for task in tasks}
            self.assertEqual(by_topic["Keep"].raw["discovery"]["behavior_test"], "configured")
            self.assertEqual(by_topic["Skip"].raw["discovery"]["behavior_test"], "not_configured")
            self.assertEqual(manifest["behavior_test"], "not_configured")
            self.assertEqual(by_topic["Keep"].spec["checks"][-1]["type"], "project_test")
            self.assertTrue(all(item["type"] != "project_test" for item in by_topic["Skip"].spec["checks"]))

    def test_split_command_writes_training_before_exam_and_passes_the_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            java = root / "alpha" / "src" / "Client.java"
            self._write(java, "public class Client {\n    public void run() { return; }\n}\n")
            self._write(
                root / "alpha/src/A.java",
                "public class A {\n"
                "    public void go() {\n"
                "        Client made = new Client();\n"
                "        made.run();\n"
                "    }\n"
                "}\n",
            )
            self._write(root / "alpha/src/B.java", OTHER.replace("Trainer", "B"))
            usage = root / "usage.json"
            usage.write_text(
                json.dumps({
                    "concepts": [{
                        "label": "Client",
                        "source": "alpha",
                        "source_file": "src/Client.java",
                        "source_location": "L1",
                        "score": 4,
                        "used_by": ["alpha/src/A.java", "alpha/src/B.java"],
                    }]
                }),
                encoding="utf-8",
            )
            corpus = root / "corpus"
            corpus.mkdir()
            (corpus / "notes.txt").write_text("unrelated corpus text\n", encoding="utf-8")
            code = main([
                "split",
                "--usage",
                str(usage),
                "--out",
                str(root / "split.json"),
                "--sources",
                str(root),
                "--corpus",
                str(corpus),
                "--tasks",
                str(root / "exam"),
                "--train-tasks",
                str(root / "train"),
                "--domain",
                "notes",
            ])
            self.assertEqual(code, 0)
            manifest = json.loads((root / "split.json").read_text(encoding="utf-8"))
            self.assertNotEqual(manifest["pretraining_overlap"], "not_configured")
            self.assertIn(str(corpus), json.dumps(manifest["pretraining_overlap"]))
            self.assertIn("train_concepts", manifest)
            self.assertNotIn("repeated_rows", manifest)
            self.assertIn("Usage weight is recorded for each training file.", (root / "split.md").read_text(encoding="utf-8"))
            train_answer = (root / "train" / "train-1" / "known_good" / "answer.txt").read_text(encoding="utf-8")
            exam = json.loads((root / "exam" / "exam-1" / "candidate.json").read_text(encoding="utf-8"))
            self.assertEqual(exam["spec"]["checks"][0]["training"], [train_answer])

    def test_lora_requires_a_passing_oracle_and_lists_the_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pack = root / "pack"
            pack.mkdir()
            (pack / "pack.json").write_text(
                json.dumps({"domain": "notes", "writer": "envelope", "oracles": []}),
                encoding="utf-8",
            )
            row = root / "rows" / "fresh"
            (row / "known_good").mkdir(parents=True)
            (row / "known_good" / "answer.java").write_text("public class Fresh { public int value() { return 1; } }\n", encoding="utf-8")
            (row / "candidate.json").write_text(
                json.dumps({
                    "domain": "notes",
                    "task_id": "fresh",
                    "split": "training",
                    "source_pin": "temp",
                    "prompt": "Show a caller of Fresh.",
                }),
                encoding="utf-8",
            )
            skipped = export_lora(
                load_pack(pack),
                root / "rows",
                [],
                root / "skipped.jsonl",
                formats=("instruct",),
                threshold=0.85,
                allow_empty_holdout=True,
            )
            self.assertEqual(skipped["written"], [])
            self.assertIn("skipped", skipped["rejected"][0]["reasons"][0])
            (pack / "pack.json").write_text(
                json.dumps({
                    "domain": "notes",
                    "writer": "envelope",
                    "oracles": [{"type": "command", "argv_field": "spec.oracle_argv"}],
                }),
                encoding="utf-8",
            )
            raw = json.loads((row / "candidate.json").read_text(encoding="utf-8"))
            raw["spec"] = {
                "oracle_argv": [
                    sys.executable,
                    "-c",
                    "import pathlib,sys; sys.exit(0 if pathlib.Path('answer.java').read_text().strip() else 1)",
                ]
            }
            (row / "candidate.json").write_text(json.dumps(raw), encoding="utf-8")
            written = export_lora(
                load_pack(pack),
                root / "rows",
                [],
                root / "rows.jsonl",
                formats=("instruct",),
                threshold=0.85,
                allow_empty_holdout=True,
            )
            self.assertEqual([item["id"] for item in written["written"]], ["fresh"])
            sidecar = json.loads(Path(written["sidecar"]).read_text(encoding="utf-8"))
            line = json.loads((root / "rows.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(sidecar["instruct"], [line])

    def _write(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def _commit(self, repo: Path) -> None:
        repo.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
        subprocess.run(
            ["git", "-C", str(repo), "-c", "user.email=t@e", "-c", "user.name=t", "commit", "--allow-empty", "-m", "pin"],
            check=True,
            capture_output=True,
        )
