"""One test for each step of the evaluation process."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.clones import containment, files_too_close, jaccard, minhash_jaccard, shared_ngrams
from slm_test_gen.gate import admit
from slm_test_gen.lora import export_lora
from slm_test_gen.oracles import judge_answer, run_oracles
from slm_test_gen.pack import load_candidate, load_pack
from slm_test_gen.split import (
    assign_split,
    build_manifest,
    exam_prompt,
    record_development_split,
    source_commits,
    write_exam_tasks,
    write_training_tasks,
)
from slm_test_gen.syntax import answer_uses, caller_span, caller_span_with_imports, declaration_text, parses_on_its_own
from slm_test_gen.usage import analyze_graphs


JAVA = """\
public class Client {
    public void run() {
        return;
    }
}
"""

CALLER = """\
public class ExamCaller {
    public void run() {
        Client client = new Client();
        client.run();
    }
}
"""

OTHER_CALLER = """\
public class Trainer {
    public void go() {
        Client made = new Client();
        int marker = 17;
        String note = "other-caller-marker-value";
        made.run();
    }
}
"""

KOTLIN = """\
class Client {
    fun run(): String {
        return "ok"
    }
}
"""

RENAMED = """\
public class Other {
    public void go() {
        return;
    }
}
"""

DIFFERENT = """\
public class Other {
    public int go() {
        return 1;
    }
}
"""


class PlanTest(unittest.TestCase):
    def test_declaration_must_parse_on_its_own(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            java = root / "alpha" / "src" / "Client.java"
            kotlin = root / "alpha" / "src" / "Client.kt"
            yaml = root / "alpha" / "github" / "dco.yml"
            java.parent.mkdir(parents=True)
            yaml.parent.mkdir(parents=True)
            java.write_text(JAVA, encoding="utf-8")
            kotlin.write_text(KOTLIN, encoding="utf-8")
            yaml.write_text("require: true\n", encoding="utf-8")
            self.assertTrue(parses_on_its_own(root, {"source": "alpha", "source_file": "src/Client.java", "label": "Client", "source_location": "L1"}))
            self.assertTrue(parses_on_its_own(root, {"source": "alpha", "source_file": "src/Client.kt", "label": "Client", "source_location": "L1"}))
            self.assertFalse(parses_on_its_own(root, {"source": "alpha", "source_file": "github/dco.yml", "label": "require", "source_location": "L1"}))
            self.assertIsNone(declaration_text(b"return x + 1;\n", ".java", "return", 0))
            graph = root / "alpha" / "graphify-out" / "graph.json"
            graph.parent.mkdir()
            graph.write_text("{}", encoding="utf-8")
            payload = {
                "nodes": [
                    {"id": "class", "label": "Client", "source_file": "src/Client.java", "source_location": "L1"},
                    {"id": "key", "label": "require", "source_file": "github/dco.yml", "source_location": "L1"},
                    {"id": "a", "label": "A", "source_file": "other/A.java"},
                    {"id": "b", "label": "B", "source_file": "other/B.java"},
                    {"id": "c", "label": "C", "source_file": "other/C.java"},
                    {"id": "d", "label": "D", "source_file": "other/D.java"},
                ],
                "edges": [
                    {"source": "a", "target": "class", "relation": "calls"},
                    {"source": "b", "target": "class", "relation": "calls"},
                    {"source": "c", "target": "key", "relation": "calls"},
                    {"source": "d", "target": "key", "relation": "calls"},
                ],
            }
            report = analyze_graphs([(str(graph), payload)], sources=root)
            labels = [item["label"] for item in report["concepts"]]
            self.assertEqual(labels, ["Client"])

    def test_split_holds_one_example_and_keeps_one(self) -> None:
        plan = assign_split([
            {"label": "Pair", "score": 2, "used_by": ["alpha/A.java", "alpha/B.java"]},
        ])
        row = plan["concepts"][0]
        self.assertTrue(row["on_exam"])
        self.assertEqual(len(row["exam_files"]), 1)
        self.assertEqual(len(row["train_files"]), 1)
        self.assertEqual(set(plan["exam_files"]) & set(plan["train_files"]), set())

    def test_a_file_is_not_on_both_sides(self) -> None:
        plan = assign_split([
            {"label": "Heavy", "score": 10, "used_by": ["shared/S.java", "heavy/H.java"]},
            {"label": "Light", "score": 2, "used_by": ["shared/S.java", "light/L.java"]},
        ])
        self.assertEqual(set(plan["exam_files"]) & set(plan["train_files"]), set())
        sides = {}
        for name in plan["exam_files"]:
            sides[name] = "exam"
        for name in plan["train_files"]:
            self.assertNotIn(name, sides)

    def test_concept_with_no_training_file_left_is_omitted(self) -> None:
        plan = assign_split([
            {"label": "One", "score": 10, "used_by": ["a/A.java", "a/X.java"]},
            {"label": "Two", "score": 9, "used_by": ["b/B.java", "b/Y.java"]},
            {"label": "OnlyTraining", "score": 2, "used_by": ["a/X.java", "b/Y.java"]},
        ])
        taken = next(row for row in plan["concepts"] if row["label"] == "OnlyTraining")
        self.assertFalse(taken["on_exam"])
        self.assertEqual(taken["exam_files"], [])

    def test_heavier_concept_keeps_most_callers_in_training(self) -> None:
        plan = assign_split([
            {"label": "Wide", "score": 20, "used_by": [f"wide/{name}.java" for name in "ABCDE"]},
        ])
        row = plan["concepts"][0]
        self.assertGreater(len(row["train_files"]), len(row["exam_files"]))
        self.assertEqual(len(row["exam_files"]), 2)
        self.assertEqual(len(row["train_files"]), 3)

    def test_indented_copy_is_the_same_item(self) -> None:
        flat = "public class Client { void run() { return; } }\n"
        indented = "\n    public class Client {\n        void run() {\n            return;\n        }\n    }\n"
        self.assertTrue(files_too_close(flat, indented))

    def test_renamed_declaration_is_a_semantic_clone(self) -> None:
        self.assertTrue(files_too_close(JAVA, RENAMED, suffix=".java"))
        self.assertFalse(files_too_close(JAVA, DIFFERENT, suffix=".java"))

    def test_minhash_jaccard_follows_the_stack_threshold(self) -> None:
        words = [f"token{index}" for index in range(40)]
        left = " ".join(words)
        right = " ".join(words[:-2] + ["changed", "words"])
        self.assertGreater(jaccard(_grams(words), _grams(words[:-2] + ["changed", "words"])), 0.85)
        self.assertTrue(files_too_close(left, right))
        far = " ".join(f"other{index}" for index in range(40))
        self.assertLess(minhash_jaccard(left, far), 0.85)
        self.assertFalse(files_too_close(left, far))

    def test_a_short_span_inside_a_longer_file_is_too_close(self) -> None:
        span_tokens = [f"token{index}" for index in range(30)]
        span = " ".join(span_tokens)
        long = " ".join(f"other{index}" for index in range(30)) + " " + span
        self.assertLess(jaccard(_grams(span_tokens), _grams(long.split())), 0.85)
        self.assertGreater(containment(_grams(span_tokens), _grams(long.split())), 0.85)
        self.assertTrue(files_too_close(long, span))

    def test_exam_task_ignores_formatting_and_rejects_a_token_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "alpha" / "src" / "ExamCaller.java"
            source.parent.mkdir(parents=True)
            body = CALLER + ("// " + ("padding " * 20) + "\n")
            source.write_text(body, encoding="utf-8")
            concepts = [{"label": "Client", "score": 2, "used_by": ["alpha/src/ExamCaller.java", "alpha/src/Other.java"]}]
            (root / "alpha" / "src" / "Other.java").write_text("public class Other {}\n", encoding="utf-8")
            manifest = build_manifest(concepts, max_repeat=1)
            tasks = write_exam_tasks(manifest, root, root / "tasks", domain="notes")
            self.assertEqual(len(tasks), 1)
            candidate = load_candidate(tasks[0])
            self.assertNotIn(body.strip(), candidate.prompt)
            self.assertIn("Client", candidate.prompt)
            self.assertNotIn("alpha/src/ExamCaller.java", candidate.prompt)
            self.assertEqual(candidate.spec["checks"][0]["type"], "uses_concept")
            self.assertEqual(candidate.spec["checks"][0]["label"], "Client")
            pack = _equals_pack(root)
            held = (tasks[0] / "known_good" / "answer.txt").read_text(encoding="utf-8")
            leaked = json.loads((tasks[0] / "candidate.json").read_text(encoding="utf-8"))
            leaked["prompt"] = exam_prompt("Client") + "\n" + held
            (tasks[0] / "candidate.json").write_text(json.dumps(leaked), encoding="utf-8")
            decision = admit(
                load_candidate(tasks[0]),
                pack,
                [],
                root / "unused",
                threshold=0.85,
                allow_empty_corpus=True,
            )
            self.assertFalse(decision.admitted)
            self.assertTrue(any("prompt contains" in reason for reason in decision.reasons))
            other = (
                "public class DifferentCaller {\n"
                "    public void go() {\n"
                "        Client made = new Client();\n"
                "        made.run();\n"
                "    }\n"
                "}\n"
            )
            (tasks[0] / "known_good" / "answer.txt").write_text("\n    " + other.replace("\n", "\n    "), encoding="utf-8")
            passed = run_oracles(pack, candidate, tasks[0] / "known_good")
            self.assertEqual(passed.status, "pass", passed.detail)
            (tasks[0] / "known_bad" / "answer.txt").write_text(
                "public class Note {\n    public void go() {\n        // new Client()\n        return;\n    }\n}\n",
                encoding="utf-8",
            )
            commented = run_oracles(pack, candidate, tasks[0] / "known_bad")
            self.assertEqual(commented.status, "fail")
            (tasks[0] / "known_bad" / "answer.txt").write_text(other.replace("Client", "Widget"), encoding="utf-8")
            failed = run_oracles(pack, candidate, tasks[0] / "known_bad")
            self.assertEqual(failed.status, "fail")

    def test_generated_exam_task_is_admitted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "alpha" / "src" / "ExamCaller.java"
            source.parent.mkdir(parents=True)
            source.write_text(CALLER + ("// " + ("padding " * 20) + "\n"), encoding="utf-8")
            (root / "alpha" / "src" / "Other.java").write_text("public class Other {}\n", encoding="utf-8")
            concepts = [{"label": "Client", "score": 4, "used_by": ["alpha/src/ExamCaller.java", "alpha/src/Other.java"]}]
            manifest = build_manifest(concepts, max_repeat=8)
            tasks = write_exam_tasks(manifest, root, root / "tasks", domain="notes")
            decision = admit(
                load_candidate(tasks[0]),
                _equals_pack(root),
                [],
                root / "out",
                threshold=0.85,
                allow_empty_corpus=True,
            )
            self.assertTrue(decision.admitted, msg=decision.reasons)

    def test_renamed_local_caller_is_admitted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "alpha" / "src" / "ExamCaller.java"
            source.parent.mkdir(parents=True)
            source.write_text(CALLER + ("// " + ("padding " * 20) + "\n"), encoding="utf-8")
            (root / "alpha" / "src" / "Other.java").write_text("public class Other {}\n", encoding="utf-8")
            concepts = [{"label": "Client", "score": 4, "used_by": ["alpha/src/ExamCaller.java", "alpha/src/Other.java"]}]
            manifest = build_manifest(concepts, max_repeat=8)
            tasks = write_exam_tasks(manifest, root, root / "tasks", domain="notes")
            pack = _equals_pack(root)
            decision = admit(
                load_candidate(tasks[0]),
                pack,
                [],
                root / "out",
                threshold=0.85,
                allow_empty_corpus=True,
            )
            self.assertTrue(decision.admitted, msg=decision.reasons)
            dropped = (
                "public void go(Client client) {\n"
                "    String clientRenamed = \"\";\n"
                "    client.run();\n"
                "}\n"
            )
            (tasks[0] / "known_good" / "answer.txt").write_text(dropped, encoding="utf-8")
            rejected = admit(
                load_candidate(tasks[0]),
                pack,
                [],
                root / "out-renamed",
                threshold=0.85,
                allow_empty_corpus=True,
            )
            self.assertFalse(rejected.admitted)
            self.assertEqual(rejected.good_status, "pass")
            self.assertEqual(rejected.bad_status, "fail")
            self.assertTrue(any("renamed local failed" in reason for reason in rejected.reasons))

    def test_training_prompt_matches_the_exam_and_drops_the_header(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            header = "/*\n * Copyright 2024 Example.\n */\n"
            exam = root / "alpha" / "src" / "Exam.java"
            train = root / "alpha" / "src" / "Train.java"
            exam.parent.mkdir(parents=True)
            exam.write_text(header + CALLER, encoding="utf-8")
            train.write_text(header + OTHER_CALLER, encoding="utf-8")
            concepts = [{
                "label": "Client",
                "source": "alpha",
                "source_file": "src/Client.java",
                "score": 2,
                "used_by": ["alpha/src/Exam.java", "alpha/src/Train.java"],
            }]
            manifest = build_manifest(concepts, max_repeat=8)
            exam_tasks = write_exam_tasks(manifest, root, root / "exam", domain="notes")
            train_tasks = write_training_tasks(manifest, root, root / "train", domain="notes")
            exam_row = load_candidate(exam_tasks[0])
            train_row = load_candidate(train_tasks[0])
            self.assertEqual(exam_row.prompt, train_row.prompt)
            self.assertIn("Write a caller", exam_row.prompt)
            self.assertIn("alpha/src/Client.java", exam_row.prompt)
            self.assertNotIn("alpha/src/Exam.java", exam_row.prompt)
            self.assertEqual(exam_row.spec["checks"][0]["type"], "uses_concept")
            good = (exam_tasks[0] / "known_good" / "answer.txt").read_text(encoding="utf-8")
            self.assertNotIn("Copyright", good)
            self.assertIn("new Client()", good)
            bad = (exam_tasks[0] / "known_bad" / "answer.txt").read_text(encoding="utf-8")
            self.assertIn("ClientBroken", bad)
            self.assertNotIn("Copyright", bad)
            self.assertEqual(len(train_tasks), 1)

    def test_known_good_keeps_the_import_the_caller_uses(self) -> None:
        source = """\
/*
 * Copyright 2024 Example.
 */
import java.util.List;
import com.acme.Unused;

public class ExamCaller {
    public void run() {
        List<Client> items = names();
        Client client = new Client();
        client.run();
    }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "alpha" / "src" / "ExamCaller.java"
            path.parent.mkdir(parents=True)
            path.write_text(source, encoding="utf-8")
            manifest = {
                "exam_files": ["alpha/src/ExamCaller.java"],
                "train_files": [],
                "concepts": [{
                    "label": "Client",
                    "source": "alpha",
                    "source_file": "src/Client.java",
                    "exam_files": ["alpha/src/ExamCaller.java"],
                    "train_files": [],
                }],
            }
            tasks = write_exam_tasks(manifest, root, root / "exam", domain="notes")
            self.assertEqual(len(tasks), 1)
            good = (tasks[0] / "known_good" / "answer.txt").read_text(encoding="utf-8")
            self.assertIn("import java.util.List;", good)
            self.assertNotIn("Unused", good)
            self.assertNotIn("Copyright", good)
            self.assertIn("new Client()", good)
            row = load_candidate(tasks[0])
            self.assertEqual(
                row.prompt,
                exam_prompt(
                    "Client",
                    "alpha",
                    "src/Client.java",
                    row_id="Client\nalpha/src/Client.java",
                ),
            )
            self.assertNotIn("import", row.prompt)
            bad = (tasks[0] / "known_bad" / "answer.txt").read_text(encoding="utf-8")
            self.assertIn("ClientBroken", bad)
            self.assertIn("import java.util.List;", bad)
            self.assertNotIn("Unused", bad)

    def test_a_renamed_shape_clone_is_not_a_train_exam_pair(self) -> None:
        renamed = CALLER.replace("ExamCaller", "Trainer")
        self.assertTrue(files_too_close(CALLER, renamed, suffix=".java"))
        copy_span = caller_span(CALLER, ".java", "Client")
        self.assertIn("near-copy", judge_answer(copy_span or "", ".java", "Client", [copy_span or ""]))
        different = caller_span(OTHER_CALLER, ".java", "Client")
        self.assertEqual(judge_answer(different or "", ".java", "Client", [copy_span or ""]), "")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exam = root / "alpha" / "src" / "Exam.java"
            train = root / "alpha" / "src" / "Train.java"
            exam.parent.mkdir(parents=True)
            exam.write_text(CALLER, encoding="utf-8")
            train.write_text(renamed, encoding="utf-8")
            manifest = {
                "exam_files": ["alpha/src/Exam.java"],
                "train_files": ["alpha/src/Train.java"],
                "concepts": [{
                    "label": "Client",
                    "source": "alpha",
                    "source_file": "src/Client.java",
                    "exam_files": ["alpha/src/Exam.java"],
                    "train_files": ["alpha/src/Train.java"],
                }],
            }
            self.assertEqual(write_exam_tasks(manifest, root, root / "clone-exam", domain="notes"), [])
            self.assertEqual(write_training_tasks(manifest, root, root / "clone-train", domain="notes"), [])

            train.write_text(OTHER_CALLER, encoding="utf-8")
            exam_tasks = write_exam_tasks(manifest, root, root / "exam", domain="notes")
            train_tasks = write_training_tasks(manifest, root, root / "train", domain="notes")
            self.assertEqual(len(exam_tasks), 1)
            self.assertEqual(len(train_tasks), 1)
            exam_row = load_candidate(exam_tasks[0])
            train_row = load_candidate(train_tasks[0])
            self.assertIn("alpha/src/Client.java", exam_row.prompt)
            self.assertNotIn("alpha/src/Exam.java", exam_row.prompt)
            self.assertNotIn("alpha/src/Train.java", exam_row.prompt)
            good = (exam_tasks[0] / "known_good" / "answer.txt").read_text(encoding="utf-8")
            self.assertNotIn(good.strip(), exam_row.prompt)
            self.assertEqual(exam_row.spec["checks"][0]["training"], [different])
            self.assertEqual(train_row.spec["checks"][0]["training"], [good])
            pack = _equals_pack(root)
            held = run_oracles(pack, exam_row, exam_tasks[0] / "known_good")
            self.assertEqual(held.status, "pass", held.detail)
            broken = run_oracles(pack, exam_row, exam_tasks[0] / "known_bad")
            self.assertEqual(broken.status, "fail")
            trained = run_oracles(pack, train_row, train_tasks[0] / "known_good")
            self.assertEqual(trained.status, "pass", trained.detail)

    def test_training_near_copies_are_recorded(self) -> None:
        near = """\
public class Helper {
    public void start() {
        Client built = new Client();
        int flag = 18;
        String note = "near-copy-marker-value";
        built.run();
    }
}
"""
        left = caller_span_with_imports(OTHER_CALLER, ".java", "Client")
        right = caller_span_with_imports(near, ".java", "Client")
        self.assertTrue(files_too_close(left or "", right or "", suffix=".java"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "alpha" / "src" / "Train.java"
            second = root / "alpha" / "src" / "TrainNear.java"
            alone = root / "alpha" / "src" / "Only.java"
            first.parent.mkdir(parents=True)
            first.write_text(OTHER_CALLER, encoding="utf-8")
            second.write_text(near, encoding="utf-8")
            alone.write_text(CALLER, encoding="utf-8")
            manifest = {
                "exam_files": [],
                "train_files": ["alpha/src/Train.java", "alpha/src/TrainNear.java"],
                "concepts": [{
                    "label": "Client",
                    "source": "alpha",
                    "source_file": "src/Client.java",
                    "exam_files": [],
                    "train_files": ["alpha/src/Train.java", "alpha/src/TrainNear.java"],
                }],
            }
            tasks = write_training_tasks(manifest, root, root / "train", domain="notes")
            self.assertEqual(len(tasks), 1)
            self.assertEqual(manifest["training_spans_seen"], 2)
            self.assertEqual(manifest["training_rows_written"], 1)
            self.assertEqual(manifest["training_near_copies_removed"], 1)
            unique = {
                "exam_files": [],
                "train_files": ["alpha/src/Only.java"],
                "concepts": [{
                    "label": "Client",
                    "source": "alpha",
                    "source_file": "src/Client.java",
                    "exam_files": [],
                    "train_files": ["alpha/src/Only.java"],
                }],
            }
            one = write_training_tasks(unique, root, root / "alone", domain="notes")
            self.assertEqual(len(one), 1)
            self.assertEqual(unique["training_near_copies_removed"], 0)

    def test_one_training_file_is_not_repeated_by_weight(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            java = root / "alpha" / "src" / "Client.java"
            exam = root / "alpha" / "src" / "Exam.java"
            other = root / "alpha" / "src" / "OtherExam.java"
            train = root / "alpha" / "src" / "Train.java"
            copy = root / "alpha" / "src" / "TrainCopy.java"
            java.parent.mkdir(parents=True)
            java.write_text(JAVA, encoding="utf-8")
            exam.write_text(CALLER, encoding="utf-8")
            train.write_text(OTHER_CALLER, encoding="utf-8")
            other.write_text(
                "public class OtherExam {\n"
                "    public String go() {\n"
                "        Client client = new Client();\n"
                "        String label = \"second-exam-caller\";\n"
                "        client.run();\n"
                "        return label;\n"
                "    }\n"
                "}\n",
                encoding="utf-8",
            )
            copy.write_text(OTHER_CALLER, encoding="utf-8")
            manifest = build_manifest(
                [{
                    "label": "Client",
                    "source": "alpha",
                    "source_file": "src/Client.java",
                    "source_location": "L1",
                    "score": 4,
                    "used_by": ["alpha/src/Exam.java", "alpha/src/Train.java"],
                }],
                sources=root,
                max_repeat=8,
            )
            self.assertEqual(manifest["distinct_train_files"], 1)
            self.assertEqual(manifest["usage_weights"]["alpha/src/Train.java"], 4)
            self.assertNotIn("repeated_rows", manifest)
            self.assertNotIn("file_copies", manifest)
            tasks = write_training_tasks(manifest, root, root / "weighted", domain="notes")
            self.assertEqual(len(tasks), 1)
            shared = {
                "exam_files": ["alpha/src/Exam.java", "alpha/src/OtherExam.java"],
                "train_files": ["alpha/src/Train.java", "alpha/src/TrainCopy.java"],
                "concepts": [
                    {
                        "label": "Client",
                        "source": "alpha",
                        "source_file": "src/Client.java",
                        "exam_files": ["alpha/src/Exam.java"],
                        "train_files": ["alpha/src/Train.java", "alpha/src/Train.java"],
                    },
                    {
                        "label": "Client",
                        "source": "beta",
                        "source_file": "src/Client.java",
                        "exam_files": ["alpha/src/OtherExam.java"],
                        "train_files": ["alpha/src/Train.java", "alpha/src/TrainCopy.java"],
                    },
                ],
            }
            once = write_training_tasks(shared, root, root / "once", domain="notes")
            self.assertEqual([load_candidate(task).raw["source_pin"] for task in once], ["alpha/src/Train.java"])

    def test_shared_10gram_is_recorded_and_does_not_reject(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            java = root / "alpha" / "src" / "Client.java"
            exam = root / "alpha" / "src" / "ExamSide.java"
            train = root / "alpha" / "src" / "TrainSide.java"
            java.parent.mkdir(parents=True)
            java.write_text(JAVA, encoding="utf-8")
            shared = "\n".join(
                [
                    "        int alpha = 1;",
                    "        int beta = 2;",
                    "        int gamma = 3;",
                    "        int delta = 4;",
                ]
            )
            exam_extras = "\n".join(f"        int exam{index} = {index};" for index in range(30))
            train_extras = "\n".join(f"        int train{index} = {index};" for index in range(30))
            exam.write_text(
                "public class ExamSide {\n"
                "    public void run() {\n"
                "        Client client = new Client();\n"
                f"{shared}\n{exam_extras}\n"
                "        client.run();\n"
                "    }\n"
                "}\n",
                encoding="utf-8",
            )
            train.write_text(
                "public class TrainSide {\n"
                "    public int go(Client client) {\n"
                "        int marker = 17;\n"
                "        String note = \"training-caller-marker\";\n"
                f"{shared}\n{train_extras}\n"
                "        client.run();\n"
                "        return marker;\n"
                "    }\n"
                "}\n",
                encoding="utf-8",
            )
            manifest = build_manifest(
                [{
                    "label": "Client",
                    "source": "alpha",
                    "source_file": "src/Client.java",
                    "source_location": "L1",
                    "score": 2,
                    "used_by": ["alpha/src/ExamSide.java", "alpha/src/TrainSide.java"],
                }],
                sources=root,
            )
            self.assertEqual(manifest["behavior_test"], "not_configured")
            self.assertEqual(
                manifest["shared_10gram_pairs"],
                [{"exam": "alpha/src/ExamSide.java", "training": "alpha/src/TrainSide.java"}],
            )
            self.assertEqual([row["label"] for row in manifest["concepts"]], ["Client"])
            exam_tasks = write_exam_tasks(manifest, root, root / "exam", domain="notes")
            train_tasks = write_training_tasks(manifest, root, root / "train", domain="notes")
            self.assertEqual(len(exam_tasks), 1)
            self.assertEqual(len(train_tasks), 1)
            prompt = load_candidate(exam_tasks[0]).prompt
            self.assertIn("alpha/src/Client.java", prompt)
            self.assertNotIn("alpha/src/ExamSide.java", prompt)
            self.assertNotIn("alpha/src/TrainSide.java", prompt)

    def test_one_exam_file_answers_one_concept(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = root / "alpha" / "src" / "Shared.java"
            shared.parent.mkdir(parents=True)
            shared.write_text(CALLER, encoding="utf-8")
            (root / "alpha" / "src" / "Heavy.java").write_text(
                OTHER_CALLER.replace("Trainer", "HeavyCaller"), encoding="utf-8"
            )
            (root / "alpha" / "src" / "Light.java").write_text(
                "public class LightCaller {\n"
                "    public String go() {\n"
                "        Client client = new Client();\n"
                "        String label = \"second-exam-caller\";\n"
                "        client.run();\n"
                "        return label;\n"
                "    }\n"
                "}\n",
                encoding="utf-8",
            )
            concepts = [
                {"label": "Client", "score": 10, "used_by": ["alpha/src/Shared.java", "alpha/src/Heavy.java"]},
                {"label": "Client", "source": "other", "source_file": "src/Client.java", "score": 2,
                 "used_by": ["alpha/src/Shared.java", "alpha/src/Light.java"]},
            ]
            manifest = build_manifest(concepts, max_repeat=1)
            tasks = write_exam_tasks(manifest, root, root / "tasks", domain="notes")
            pins = [load_candidate(task).raw["source_pin"] for task in tasks]
            self.assertEqual(len(pins), len(set(pins)))
            self.assertEqual(len(tasks), 1)

    def test_manifest_is_disjoint_and_repeats_by_weight(self) -> None:
        manifest = build_manifest(
            [{"label": "Wide", "score": 4, "used_by": ["a/A.java", "a/B.java"]}],
            max_repeat=8,
        )
        self.assertEqual(set(manifest["exam_files"]) & set(manifest["train_files"]), set())
        self.assertTrue(all(row["train_files"] for row in manifest["concepts"]))
        self.assertEqual(manifest["distinct_train_files"], 1)
        train_file = manifest["train_files"][0]
        self.assertEqual(manifest["usage_weights"][train_file], 4)
        self.assertEqual(set(manifest["usage_weights"]), set(manifest["train_files"]))
        self.assertNotIn("repeated_rows", manifest)
        self.assertNotIn("file_copies", manifest)

    def test_lora_drops_a_near_copy_of_an_exam_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pack = _empty_pack(root)
            copied = _training_row(root / "copied", JAVA)
            fresh = _training_row(root / "fresh", "public class Fresh { public void other() { int value = 1; } }\n")
            report = export_lora(
                pack,
                root,
                [],
                root / "rows.jsonl",
                formats=("instruct",),
                threshold=0.85,
                allow_empty_holdout=True,
                exam_texts=[("alpha/src/Client.java", RENAMED)],
            )
            self.assertEqual([item["task_id"] for item in report["written"]], ["fresh"])
            self.assertIn("near-copy of an exam file", report["rejected"][0]["reasons"][0])
            self.assertTrue(copied.is_dir())
            self.assertTrue(fresh.is_dir())

    def test_a_typed_receiver_counts_and_a_training_copy_fails(self) -> None:
        used = (
            "public class Use {\n"
            "    public void go(Client client) {\n"
            "        client.run();\n"
            "    }\n"
            "}\n"
        )
        idle = (
            "public class Idle {\n"
            "    public void go(Client client) {\n"
            "        return;\n"
            "    }\n"
            "}\n"
        )
        self.assertTrue(answer_uses(used, ".java", "Client"))
        self.assertFalse(answer_uses(idle, ".java", "Client"))
        self.assertIn("near-copy", judge_answer(used, ".java", "Client", [used]))
        other = (
            "public class DifferentCaller {\n"
            "    public void go() {\n"
            "        Client made = new Client();\n"
            "        int marker = 17;\n"
            "        String note = \"other-caller-marker-value\";\n"
            "        made.run();\n"
            "    }\n"
            "}\n"
        )
        self.assertEqual(judge_answer(other, ".java", "Client", [used]), "")

    def test_manifest_records_commit_and_shared_10grams(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init"], cwd=root, check=True, capture_output=True)
            subprocess.run(
                ["git", "-C", root, "-c", "user.email=test@example.com", "-c", "user.name=test",
                 "commit", "--allow-empty", "-m", "pin"],
                check=True,
                capture_output=True,
            )
            commits = source_commits(root)
            self.assertEqual(len(commits), 1)
            self.assertEqual(len(commits[0]["commit"]), 40)
            words = [f"token{index}" for index in range(12)]
            self.assertTrue(shared_ngrams(" ".join(words), " ".join(words)))
            self.assertFalse(shared_ngrams(" ".join(words), " ".join(f"other{index}" for index in range(12))))
            manifest = build_manifest(
                [{"label": "Wide", "score": 4, "used_by": ["a/A.java", "a/B.java"]}],
                sources=root,
            )
            self.assertEqual(manifest["behavior_test"], "not_configured")
            self.assertEqual(manifest["upstream_commits"][0]["commit"], commits[0]["commit"])

    def test_project_test_passes_the_good_answer_and_fails_the_bad(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            answer = root / "alpha" / "src" / "Answer.java"
            answer.parent.mkdir(parents=True)
            answer.write_text(
                "public class Answer {\n"
                "    public void answer(Client client) {\n"
                "        client.run();\n"
                "    }\n"
                "}\n",
                encoding="utf-8",
            )
            exam_manifest = {
                "behavior_test": "not_configured",
                "concepts": [{
                    "label": "Client",
                    "source": "alpha",
                    "source_file": "src/Client.java",
                    "exam_files": ["alpha/src/Answer.java"],
                    "train_files": [],
                }],
            }
            train_manifest = {
                "concepts": [],
                "train_concepts": [{
                    "label": "Client",
                    "source": "alpha",
                    "source_file": "src/Client.java",
                    "exam_files": [],
                    "train_files": ["alpha/src/Answer.java"],
                }],
            }

            def project_check(concept_row: dict, rel: str) -> dict:
                self.assertEqual(concept_row["label"], "Client")
                self.assertEqual(rel, "alpha/src/Answer.java")
                return {
                    "type": "project_test",
                    "path": "answer.txt",
                    "timeout_seconds": 60,
                    "argv": [sys.executable, "-c", _EXECUTE_ANSWER],
                }

            exam_tasks = write_exam_tasks(
                exam_manifest, root, root / "exam", domain="notes", project_check=project_check
            )
            train_tasks = write_training_tasks(
                train_manifest, root, root / "train", domain="notes", project_check=project_check
            )
            self.assertEqual(len(exam_tasks), 1)
            self.assertEqual(len(train_tasks), 1)
            self.assertEqual(exam_manifest["behavior_test"], "configured")
            exam = load_candidate(exam_tasks[0])
            trained = load_candidate(train_tasks[0])
            self.assertEqual(exam.raw["discovery"]["behavior_test"], "configured")
            self.assertEqual(trained.raw["discovery"]["behavior_test"], "configured")
            self.assertEqual(exam.spec["checks"][1]["type"], "project_test")
            self.assertEqual(trained.spec["checks"][1]["type"], "project_test")
            pack = _equals_pack(root)
            isolated = root / "isolated"
            _copy_project_check(exam_tasks[0], isolated)
            candidate = load_candidate(isolated)
            good = run_oracles(pack, candidate, isolated / "known_good")
            self.assertEqual(good.status, "pass", good.detail)
            bad = run_oracles(pack, candidate, isolated / "known_bad")
            self.assertEqual(bad.status, "fail", bad.detail)
            stub = (
                "public void answer(Client client) {\n"
                "    // client.run();\n"
                "    return;\n"
                "}\n"
            )
            (isolated / "known_good" / "answer.txt").write_text(stub, encoding="utf-8")
            commented = run_oracles(pack, candidate, isolated / "known_good")
            self.assertEqual(commented.status, "fail", commented.detail)
            trained_result = run_oracles(pack, trained, train_tasks[0] / "known_good")
            self.assertEqual(trained_result.status, "pass", trained_result.detail)
            trained_only = root / "trained-only"
            _copy_project_check(train_tasks[0], trained_only)
            trained_pass = run_oracles(pack, load_candidate(trained_only), trained_only / "known_good")
            self.assertEqual(trained_pass.status, "pass", trained_pass.detail)

    def test_development_split_is_taken_from_training(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exam = root / "alpha" / "src" / "Exam.java"
            train = root / "alpha" / "src" / "Train.java"
            exam.parent.mkdir(parents=True)
            exam.write_text(CALLER, encoding="utf-8")
            train.write_text(OTHER_CALLER, encoding="utf-8")
            manifest = {
                "exam_files": ["alpha/src/Exam.java"],
                "train_files": ["alpha/src/Train.java"],
                "concepts": [{
                    "label": "Client",
                    "source": "alpha",
                    "source_file": "src/Client.java",
                    "exam_files": ["alpha/src/Exam.java"],
                    "train_files": ["alpha/src/Train.java"],
                }],
            }
            train_tasks = write_training_tasks(manifest, root, root / "train", domain="notes")
            self.assertEqual(len(train_tasks), 1)
            self.assertEqual(manifest["training_spans_seen"], 1)
            self.assertEqual(manifest["development_source"], "training")
            self.assertEqual(manifest["development_rows"], ["alpha/src/Train.java"])
            self.assertEqual(manifest["train_files"], ["alpha/src/Train.java"])
            self.assertNotIn("alpha/src/Train.java", manifest["exam_files"])
            self.assertEqual(
                load_candidate(train_tasks[0]).prompt,
                exam_prompt(
                    "Client",
                    "alpha",
                    "src/Client.java",
                    row_id="Client\nalpha/src/Client.java",
                ),
            )
            self.assertIn("new Client()", caller_span_with_imports(OTHER_CALLER, ".java", "Client") or "")
            record_development_split(manifest)
            self.assertEqual(manifest["development_rows"], ["alpha/src/Train.java"])
            self.assertEqual(manifest["training_spans_seen"], 1)

        empty = {"exam_files": ["alpha/src/Exam.java"], "train_files": []}
        record_development_split(empty)
        self.assertEqual(empty["development_rows"], [])
        self.assertEqual(empty["development_source"], "training")
        self.assertEqual(empty["train_files"], [])
        self.assertEqual(empty["exam_files"], ["alpha/src/Exam.java"])

        twenty = [f"t/{index:02d}.java" for index in range(1, 21)]
        held = {"exam_files": [], "train_files": list(twenty)}
        record_development_split(held)
        self.assertEqual(held["development_rows"], ["t/10.java", "t/20.java"])
        self.assertEqual(held["development_source"], "training")
        self.assertEqual(held["train_files"], twenty)

        nine = [f"t/{index:02d}.java" for index in range(1, 10)]
        short = {"exam_files": [], "train_files": list(nine)}
        record_development_split(short)
        self.assertEqual(short["development_rows"], ["t/01.java"])
        self.assertEqual(short["train_files"], nine)

        overlap = {
            "exam_files": ["t/10.java"],
            "train_files": list(twenty),
            "concepts": [{
                "exam_files": ["t/10.java"],
                "train_files": list(twenty),
            }],
        }
        record_development_split(overlap)
        self.assertEqual(overlap["development_rows"], ["t/11.java"])
        self.assertNotIn("t/10.java", overlap["development_rows"])
        self.assertEqual(overlap["train_files"], twenty)
        self.assertIn("t/10.java", overlap["train_files"])

        preset_rows = ["preset.java"]
        preset = {
            "exam_files": [],
            "train_files": list(twenty),
            "development_rows": preset_rows,
            "development_source": "training",
        }
        record_development_split(preset)
        self.assertIs(preset["development_rows"], preset_rows)
        self.assertEqual(preset["development_rows"], ["preset.java"])
        self.assertEqual(preset["train_files"], twenty)


def _copy_project_check(task: Path, dest: Path) -> None:
    payload = json.loads((task / "candidate.json").read_text(encoding="utf-8"))
    payload["spec"]["checks"] = [item for item in payload["spec"]["checks"] if item.get("type") == "project_test"]
    for name in ("known_good", "known_bad"):
        source = task / name
        if not source.is_dir():
            continue
        target = dest / name
        target.mkdir(parents=True, exist_ok=True)
        for item in source.iterdir():
            if item.is_file():
                (target / item.name).write_text(item.read_text(encoding="utf-8"), encoding="utf-8")
    (dest / "candidate.json").write_text(json.dumps(payload), encoding="utf-8")


_EXECUTE_ANSWER = r'''
import pathlib, subprocess, sys
body = pathlib.Path("answer.txt").read_text(encoding="utf-8")
pathlib.Path("Answer.java").write_text("public class Answer {\n" + body + "\n}\n", encoding="utf-8")
pathlib.Path("Client.java").write_text("""public class Client {
    public static int uses;
    public Client() { uses++; }
    public int run() { uses++; return 7; }
}
""", encoding="utf-8")
pathlib.Path("Check.java").write_text("""public class Check {
    public static void main(String[] args) {
        Client given = new Client();
        int before = Client.uses;
        new Answer().answer(given);
        if (Client.uses == before) {
            System.exit(2);
        }
    }
}
""", encoding="utf-8")
compiled = subprocess.run(["javac", "Client.java", "Answer.java", "Check.java"], capture_output=True, text=True)
if compiled.returncode != 0:
    sys.stderr.write(compiled.stderr or compiled.stdout or "")
    raise SystemExit(compiled.returncode or 1)
ran = subprocess.run(["java", "Check"], capture_output=True, text=True)
sys.stderr.write(ran.stderr or "")
sys.stdout.write(ran.stdout or "")
raise SystemExit(ran.returncode)
'''


def _grams(tokens: list[str]) -> set[str]:
    return {" ".join(tokens[index : index + 5]) for index in range(len(tokens) - 4)}


def _equals_pack(root: Path):
    pack_dir = root / "pack"
    pack_dir.mkdir(exist_ok=True)
    (pack_dir / "pack.json").write_text(
        json.dumps({"domain": "notes", "writer": "envelope", "oracles": [{"type": "file_equals", "checks": "spec.checks"}]}),
        encoding="utf-8",
    )
    return load_pack(pack_dir)


def _empty_pack(root: Path):
    pack_dir = root / "pack"
    pack_dir.mkdir()
    (pack_dir / "pack.json").write_text(
        json.dumps(
            {
                "domain": "notes",
                "writer": "envelope",
                "oracles": [{"type": "command", "argv_field": "spec.oracle_argv"}],
            }
        ),
        encoding="utf-8",
    )
    return load_pack(pack_dir)


def _training_row(directory: Path, body: str) -> Path:
    (directory / "known_good").mkdir(parents=True)
    (directory / "known_good" / "answer.java").write_text(body, encoding="utf-8")
    (directory / "candidate.json").write_text(
        json.dumps(
            {
                "domain": "notes",
                "task_id": directory.name,
                "split": "training",
                "source_pin": "temp",
                "prompt": f"Show a caller of {directory.name}.",
                "spec": {
                    "oracle_argv": [
                        sys.executable,
                        "-c",
                        "import pathlib,sys; sys.exit(0 if pathlib.Path('answer.java').read_text().strip() else 1)",
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    return directory
