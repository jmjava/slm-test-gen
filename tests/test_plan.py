"""One test for each step of the evaluation process."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.clones import files_too_close, jaccard, minhash_jaccard
from slm_test_gen.gate import admit
from slm_test_gen.lora import export_lora
from slm_test_gen.oracles import run_oracles, same_text
from slm_test_gen.pack import load_candidate, load_pack
from slm_test_gen.split import assign_split, break_token, build_manifest, exam_prompt, write_exam_tasks
from slm_test_gen.syntax import declaration_text, parses_on_its_own
from slm_test_gen.usage import analyze_graphs


JAVA = """\
public class Client {
    public void run() {
        return;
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

    def test_exam_task_ignores_formatting_and_rejects_a_token_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "alpha" / "src" / "Client.java"
            source.parent.mkdir(parents=True)
            body = JAVA + ("// " + ("padding " * 20) + "\n")
            source.write_text(body, encoding="utf-8")
            concepts = [{"label": "Client", "score": 2, "used_by": ["alpha/src/Client.java", "alpha/src/Other.java"]}]
            (root / "alpha" / "src" / "Other.java").write_text("public class Other {}\n", encoding="utf-8")
            manifest = build_manifest(concepts, max_repeat=1)
            tasks = write_exam_tasks(manifest, root, root / "tasks", domain="notes")
            self.assertEqual(len(tasks), 1)
            candidate = load_candidate(tasks[0])
            self.assertNotIn(body.strip(), candidate.prompt)
            self.assertIn("Client", candidate.prompt)
            pack = _equals_pack(root)
            good = tasks[0] / "known_good" / "answer.txt"
            good.write_text("\n    " + body.replace("\n", "\n    ") + "\n", encoding="utf-8")
            passed = run_oracles(pack, candidate, tasks[0] / "known_good")
            self.assertEqual(passed.status, "pass")
            bad = break_token(body)
            self.assertFalse(same_text(body, bad))
            (tasks[0] / "known_bad" / "answer.txt").write_text(bad, encoding="utf-8")
            failed = run_oracles(pack, candidate, tasks[0] / "known_bad")
            self.assertEqual(failed.status, "fail")
            leaked = json.loads((tasks[0] / "candidate.json").read_text(encoding="utf-8"))
            leaked["prompt"] = exam_prompt("Client") + "\n" + body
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

    def test_generated_exam_task_is_admitted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "alpha" / "src" / "Client.java"
            source.parent.mkdir(parents=True)
            source.write_text(JAVA + ("// " + ("padding " * 20) + "\n"), encoding="utf-8")
            (root / "alpha" / "src" / "Other.java").write_text("public class Other {}\n", encoding="utf-8")
            concepts = [{"label": "Client", "score": 4, "used_by": ["alpha/src/Client.java", "alpha/src/Other.java"]}]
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

    def test_manifest_is_disjoint_and_repeats_by_weight(self) -> None:
        manifest = build_manifest(
            [{"label": "Wide", "score": 4, "used_by": ["a/A.java", "a/B.java"]}],
            max_repeat=8,
        )
        self.assertEqual(set(manifest["exam_files"]) & set(manifest["train_files"]), set())
        self.assertTrue(all(row["train_files"] for row in manifest["concepts"]))
        self.assertEqual(manifest["distinct_train_files"], 1)
        self.assertEqual(manifest["repeated_rows"], 4)
        self.assertGreater(manifest["repeated_rows"], manifest["distinct_train_files"])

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
        json.dumps({"domain": "notes", "writer": "envelope", "oracles": []}),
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
            }
        ),
        encoding="utf-8",
    )
    return directory
