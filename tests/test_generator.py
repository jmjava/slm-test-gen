"""Admission, Graphify classification, and LoRA export."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.cli import main
from slm_test_gen.corpus import load_corpus, near_duplicate
from slm_test_gen.graphify import commands
from slm_test_gen.oracles import run_oracles, same_text
from slm_test_gen.pack import load_candidate, load_pack
from slm_test_gen.usage import _is_test, analyze_graphs, plan_cases, weight_for


class GeneratorTest(unittest.TestCase):
    def test_examples_admit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            code = main(
                [
                    "admit",
                    "--pack",
                    str(ROOT / "packs/embabel"),
                    "--candidate",
                    str(ROOT / "examples/embabel/forecast-city"),
                    "--corpus",
                    str(ROOT / "examples/corpus/embabel"),
                    "--out",
                    str(out / "embabel"),
                    "--records",
                    str(out / "records"),
                ]
            )
            self.assertEqual(code, 0)
            spec = json.loads((out / "embabel" / "forecast-city.json").read_text(encoding="utf-8"))
            self.assertEqual(spec["task_id"], "forecast-city")
            self.assertIn("@Action", spec["prompt"])
            self.assertNotIn("class ForecastAction", spec["prompt"])
            self.assertTrue((out / "records" / "forecast-city.json").is_file())

            code = main(
                [
                    "admit",
                    "--pack",
                    str(ROOT / "packs/drivine"),
                    "--candidate",
                    str(ROOT / "examples/drivine/sum-counts"),
                    "--corpus",
                    str(ROOT / "examples/corpus/drivine"),
                    "--out",
                    str(out / "drivine"),
                ]
            )
            self.assertEqual(code, 0)
            task = json.loads((out / "drivine" / "sum-counts" / "task.json").read_text(encoding="utf-8"))
            self.assertEqual(task["task_spec_version"], "1")
            self.assertEqual(task["checks"][0]["expected_content"], "42\n")
            self.assertTrue((out / "drivine" / "sum-counts" / "oracle_check.py").is_file())
            self.assertFalse((out / "drivine" / "sum-counts" / "known_good").exists())

    def test_training_split_is_not_admitted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code = main(
                [
                    "admit",
                    "--pack",
                    str(ROOT / "packs/drivine"),
                    "--candidate",
                    str(ROOT / "examples/training/drivine/person-fragment"),
                    "--corpus",
                    str(ROOT / "examples/corpus/drivine"),
                    "--out",
                    str(Path(tmp) / "holdout"),
                ]
            )
            self.assertEqual(code, 1)

    def test_duplicate_and_leak_reject(self) -> None:
        self.assertFalse(near_duplicate("short prompt", "a much longer training document about something else", 0.85))
        self.assertTrue(near_duplicate("Write a Python NodeFragment named Person with a string id.", "Write a Python NodeFragment named Person with a string id.", 0.85))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            corpus.mkdir()
            prompt = (ROOT / "examples/embabel/forecast-city/candidate.json").read_text(encoding="utf-8")
            prompt_text = json.loads(prompt)["prompt"]
            (corpus / "train.jsonl").write_text(
                json.dumps({"instruction": prompt_text, "response": "copied"}) + "\n",
                encoding="utf-8",
            )
            code = main(
                [
                    "admit",
                    "--pack",
                    str(ROOT / "packs/embabel"),
                    "--candidate",
                    str(ROOT / "examples/embabel/forecast-city"),
                    "--corpus",
                    str(corpus),
                    "--out",
                    str(root / "out"),
                ]
            )
            self.assertEqual(code, 1)
            leaked = root / "leaked"
            self._copy_candidate(ROOT / "examples/drivine/sum-counts", leaked)
            raw = json.loads((leaked / "candidate.json").read_text(encoding="utf-8"))
            raw["task_id"] = "sum-leaked"
            raw["prompt"] = raw["prompt"] + "\n42"
            (leaked / "candidate.json").write_text(json.dumps(raw), encoding="utf-8")
            code = main(
                [
                    "admit",
                    "--pack",
                    str(ROOT / "packs/drivine"),
                    "--candidate",
                    str(leaked),
                    "--corpus",
                    str(ROOT / "examples/corpus/drivine"),
                    "--out",
                    str(root / "out2"),
                ]
            )
            self.assertEqual(code, 1)

    def test_discover_splits_test_and_training(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "discoveries"
            code = main(
                [
                    "discover",
                    "--pack",
                    str(ROOT / "packs/embabel"),
                    "--source-root",
                    str(ROOT / "examples/source/embabel"),
                    "--train-root",
                    str(ROOT / "examples/train/embabel"),
                    "--graph-fixture",
                    str(ROOT / "examples/fixtures/embabel-graph.json"),
                    "--out",
                    str(out),
                ]
            )
            self.assertEqual(code, 0)
            report = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["graphify"], "fixture")
            self.assertEqual([row["reason"] for row in report["test"]], ["source_only"])
            self.assertEqual(report["test"][0]["cited_file"], "src/Greeter.java")
            reasons = sorted(row["reason"] for row in report["training"])
            self.assertEqual(reasons, ["cited_in_training", "content_overlap"])
            self.assertIn("missing/NoSuch.java", report["patterns"][0]["dropped"])
            test_dir = out / report["test"][0]["path"]
            self.assertFalse((test_dir / "known_good").exists())
            self.assertTrue((test_dir / "evidence" / "src" / "Greeter.java").is_file())
            training_dir = out / "training"
            code = main(
                [
                    "lora",
                    "--pack",
                    str(ROOT / "packs/embabel"),
                    "--candidates",
                    str(training_dir),
                    "--holdout",
                    str(ROOT / "examples/holdout"),
                    "--out",
                    str(Path(tmp) / "embabel.jsonl"),
                    "--format",
                    "both",
                ]
            )
            self.assertEqual(code, 0)
            rows = [
                json.loads(line)
                for line in (Path(tmp) / "embabel.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(rows), 2)
            self.assertEqual(set(rows[0]), {"id", "topic", "instruction", "response"})
            messages = [
                json.loads(line)
                for line in (Path(tmp) / "embabel.messages.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(messages[0]["messages"][0]["role"], "system")
            code = main(
                [
                    "lora",
                    "--pack",
                    str(ROOT / "packs/embabel"),
                    "--candidates",
                    str(out / "test"),
                    "--holdout",
                    str(ROOT / "examples/holdout"),
                    "--out",
                    str(Path(tmp) / "blocked.jsonl"),
                ]
            )
            self.assertEqual(code, 1)

    def test_lora_instruct_matches_drivine_fields_and_skips_holdout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "person.jsonl"
            code = main(
                [
                    "lora",
                    "--pack",
                    str(ROOT / "packs/drivine"),
                    "--candidates",
                    str(ROOT / "examples/training/drivine"),
                    "--holdout",
                    str(ROOT / "examples/holdout"),
                    "--out",
                    str(out),
                    "--format",
                    "instruct",
                ]
            )
            self.assertEqual(code, 0)
            row = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(set(row), {"id", "topic", "instruction", "response"})
            self.assertIn("class Person", row["response"])
            self.assertNotIn("class Person", row["instruction"])

            holdout = Path(tmp) / "holdout.json"
            holdout.write_text(
                json.dumps({"prompt": row["instruction"]}) + "\n",
                encoding="utf-8",
            )
            code = main(
                [
                    "lora",
                    "--pack",
                    str(ROOT / "packs/drivine"),
                    "--candidates",
                    str(ROOT / "examples/training/drivine"),
                    "--holdout",
                    str(holdout),
                    "--out",
                    str(Path(tmp) / "blocked.jsonl"),
                    "--format",
                    "instruct",
                ]
            )
            self.assertEqual(code, 1)

    def test_envelope_pack_and_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pack_dir = root / "pack"
            pack_dir.mkdir()
            (pack_dir / "pack.json").write_text(
                json.dumps(
                    {
                        "domain": "notes",
                        "writer": "envelope",
                        "oracles": [
                            {"type": "command", "argv": ["python3", "check.py"], "include": ["check.py"]},
                            {"type": "file_equals", "checks": "spec.checks"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            candidate = root / "candidate"
            (candidate / "known_good").mkdir(parents=True)
            (candidate / "known_bad").mkdir(parents=True)
            (candidate / "known_good" / "answer.txt").write_text("ok\n", encoding="utf-8")
            (candidate / "known_bad" / "answer.txt").write_text("no\n", encoding="utf-8")
            (candidate / "check.py").write_text(
                "import sys\nfrom pathlib import Path\n"
                "sys.exit(0 if Path('answer.txt').read_text(encoding='utf-8') == 'ok\\n' else 1)\n",
                encoding="utf-8",
            )
            (candidate / "candidate.json").write_text(
                json.dumps(
                    {
                        "domain": "notes",
                        "task_id": "note-1",
                        "split": "test",
                        "source_pin": "temp",
                        "prompt": "Write the word ok and a newline.",
                        "spec": {"checks": [{"type": "file_equals", "path": "answer.txt", "expected_content": "ok\n"}]},
                    }
                ),
                encoding="utf-8",
            )
            (root / "corpus").mkdir()
            (root / "corpus" / "other.txt").write_text("A note about something unrelated.\n", encoding="utf-8")
            code = main(
                [
                    "admit",
                    "--pack",
                    str(pack_dir),
                    "--candidate",
                    str(candidate),
                    "--corpus",
                    str(root / "corpus"),
                    "--out",
                    str(root / "holdout"),
                ]
            )
            self.assertEqual(code, 0, msg=(root / "records").as_posix())
            written = json.loads((root / "holdout" / "note-1.json").read_text(encoding="utf-8"))
            self.assertEqual(written["domain"], "notes")

            sha_pack = root / "sha-pack"
            sha_pack.mkdir()
            (sha_pack / "pack.json").write_text(
                json.dumps(
                    {
                        "domain": "notes",
                        "writer": "envelope",
                        "oracles": [{"type": "file_equals", "checks": "spec.checks"}],
                    }
                ),
                encoding="utf-8",
            )
            sha_dir = root / "sha"
            (sha_dir / "known").mkdir(parents=True)
            (sha_dir / "known" / "answer.txt").write_bytes(b"foo")
            digest = hashlib.sha256(b"foo").hexdigest()
            (sha_dir / "candidate.json").write_text(
                json.dumps(
                    {
                        "domain": "notes",
                        "task_id": "sha-1",
                        "prompt": "hash",
                        "spec": {
                            "checks": [
                                {"type": "file_sha256", "path": "answer.txt", "expected_sha256": digest}
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            pack = load_pack(sha_pack)
            loaded = load_candidate(sha_dir)
            outcome = run_oracles(pack, loaded, sha_dir / "known")
            self.assertEqual(outcome.status, "pass", outcome.detail)

    def test_graphify_commands_and_client_usage(self) -> None:
        planned = commands("python", root=Path("/src"), question="actions", budget=20, depth=2)
        self.assertEqual(planned[0][1:4], ["-m", "slm_test_gen.graphify_client", "index"])
        self.assertIn("--code-only", commands("cli", root=Path("/src"), question="actions", budget=20, depth=2)[0])
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT / "src")
        completed = subprocess.run(
            [sys.executable, "-m", "slm_test_gen.graphify_client"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 2)
        self.assertNotIn("No module named 'graphify'", completed.stderr + completed.stdout)

    def test_packs_list(self) -> None:
        self.assertEqual(main(["packs", "--dir", str(ROOT / "packs")]), 0)

    def test_analyze_summary_and_weighted_lora_are_domain_neutral(self) -> None:
        graph = {
            "nodes": [
                {"id": "action", "label": "Action", "source_file": "src/Action.java"},
                {"id": "save", "label": ".save()", "source_file": "src/Action.java"},
                {"id": "run_b", "label": ".run()", "source_file": "b/Run.java"},
                {"id": "run_c", "label": ".run()", "source_file": "c/Run.java"},
                {"id": "helper", "label": "Helper", "source_file": "src/Helper.java"},
                {"id": "other", "label": "Other", "source_file": "other/NotAction.java"},
                {"id": "use", "label": ".use()", "source_file": "d/Use.java"},
                {"id": "list", "label": "List", "external": True},
            ],
            "edges": [
                {"source": "run_b", "target": "action", "relation": "calls", "source_file": "b/Run.java"},
                {"source": "run_c", "target": "action", "relation": "calls", "source_file": "c/Run.java"},
                {"source": "action", "target": "save", "relation": "method"},
                {"source": "run_b", "target": "save", "relation": "calls", "source_file": "b/Run.java"},
                {"source": "run_c", "target": "save", "relation": "calls", "source_file": "c/Run.java"},
                {"source": "action", "target": "helper", "relation": "calls", "source_file": "src/Action.java"},
                {"source": "run_b", "target": "list", "relation": "imports", "source_file": "b/Run.java"},
                {"source": "other", "target": "helper", "relation": "calls", "source_file": "other/NotAction.java"},
                {"source": "use", "target": "other", "relation": "calls", "source_file": "d/Use.java"},
            ],
        }
        other = {
            "nodes": [
                {"id": "helper", "label": "Helper", "source_file": "src/Helper.java"},
                {"id": "call", "label": ".call()", "source_file": "b/Run.java"},
            ],
            "edges": [
                {"source": "call", "target": "helper", "relation": "calls", "source_file": "b/Run.java"},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            graph_path = root / "alpha" / "graphify-out" / "graph.json"
            other_path = root / "beta" / "graphify-out" / "graph.json"
            graph_path.parent.mkdir(parents=True)
            other_path.parent.mkdir(parents=True)
            graph_path.write_text(json.dumps(graph), encoding="utf-8")
            other_path.write_text(json.dumps(other), encoding="utf-8")
            report_path = root / "usage.json"
            code = main(
                [
                    "analyze",
                    "--graph",
                    str(graph_path),
                    "--graph",
                    str(other_path),
                    "--out",
                    str(report_path),
                ]
            )
            self.assertEqual(code, 0)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            by_label = {item["label"]: item for item in report["concepts"]}
            self.assertEqual(by_label["Action"]["score"], 2)
            self.assertEqual(by_label["Action"]["source"], "alpha")
            self.assertNotIn("Helper", by_label)
            self.assertNotIn("List", by_label)
            self.assertGreaterEqual(min(item["score"] for item in report["concepts"]), 2)
            path_scores = {tuple(item["labels"]): item["score"] for item in report["paths"]}
            self.assertEqual(path_scores[(".run()", "Action")], 2)
            weights = {(item["source"], item["source_file"]): item["weight"] for item in report["weights"]}
            self.assertEqual(weights[("alpha", "src/Action.java")], 2)
            self.assertNotIn(("alpha", "src/Helper.java"), weights)
            self.assertNotIn(("beta", "src/Helper.java"), weights)
            self.assertNotIn(("alpha", "other/NotAction.java"), weights)
            self.assertEqual(weight_for(report, "alpha/src/Helper.java"), 1)
            self.assertEqual(weight_for(report, "beta/src/Helper.java"), 1)
            self.assertEqual(weight_for(report, "Action.java"), 2)
            self.assertEqual(weight_for(report, "NotAction.java"), 1)
            summary = (root / "usage.md").read_text(encoding="utf-8")
            self.assertIn("| Weight | Source | File | Concept |", summary)
            self.assertIn("| 2 | `alpha` | `src/Action.java` |", summary)
            self.assertNotIn("| Helper |", summary)
            self.assertNotIn("List", summary)

            candidate = root / "rows" / "person-fragment"
            self._copy_candidate(ROOT / "examples/training/drivine/person-fragment", candidate)
            raw = json.loads((candidate / "candidate.json").read_text(encoding="utf-8"))
            raw["discovery"] = {"cited_file": "src/Action.java"}
            (candidate / "candidate.json").write_text(json.dumps(raw), encoding="utf-8")
            weighted = root / "weighted.jsonl"
            code = main(
                [
                    "lora",
                    "--pack",
                    str(ROOT / "packs/drivine"),
                    "--candidates",
                    str(candidate),
                    "--holdout",
                    str(ROOT / "examples/holdout"),
                    "--out",
                    str(weighted),
                    "--format",
                    "instruct",
                    "--usage",
                    str(report_path),
                    "--max-repeat",
                    "2",
                ]
            )
            self.assertEqual(code, 0)
            rows = [json.loads(line) for line in weighted.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["weight"], 2)
            self.assertTrue(all(set(row) == {"id", "topic", "instruction", "response", "weight"} for row in rows))

            plain = root / "plain.jsonl"
            code = main(
                [
                    "lora",
                    "--pack",
                    str(ROOT / "packs/drivine"),
                    "--candidates",
                    str(candidate),
                    "--holdout",
                    str(ROOT / "examples/holdout"),
                    "--out",
                    str(plain),
                    "--format",
                    "instruct",
                ]
            )
            self.assertEqual(code, 0)
            plain_row = json.loads(plain.read_text(encoding="utf-8"))
            self.assertEqual(set(plain_row), {"id", "topic", "instruction", "response"})

    def test_practitioner_calls_outrank_internal_code_and_extension(self) -> None:
        graph = {
            "nodes": [
                {"id": "api", "label": "Client", "source_file": "src/main/java/com/example/Client.java"},
                {"id": "hidden", "label": "Engine", "source_file": "src/main/java/com/example/Engine.java"},
                {"id": "base", "label": "Plugin", "source_file": "src/main/java/com/example/spi/Plugin.java"},
                {"id": "app", "label": "Main", "source_file": "src/main/java/com/example/app/Main.java"},
                {"id": "demo", "label": "Demo", "source_file": "src/main/java/com/example/app/Demo.java"},
                {"id": "impl", "label": "PluginImpl", "source_file": "src/main/java/com/example/app/PluginImpl.java"},
                {"id": "sibling", "label": "Sibling", "source_file": "src/main/java/com/example/Sibling.java"},
            ],
            "edges": [
                {"source": "app", "target": "api", "relation": "calls", "source_file": "src/main/java/com/example/app/Main.java"},
                {"source": "demo", "target": "api", "relation": "calls", "source_file": "src/main/java/com/example/app/Demo.java"},
                {"source": "sibling", "target": "hidden", "relation": "calls", "source_file": "src/main/java/com/example/Sibling.java"},
                {"source": "impl", "target": "base", "relation": "implements", "source_file": "src/main/java/com/example/app/PluginImpl.java"},
                {"source": "impl", "target": "base", "relation": "inherits", "source_file": "src/main/java/com/example/app/PluginImpl.java"},
            ],
        }
        report = analyze_graphs([("graphify-out/example/graphify-out/graph.json", graph)])
        by_label = {item["label"]: item for item in report["concepts"]}
        self.assertEqual(by_label["Client"]["score"], 2)
        self.assertEqual(by_label["Client"]["internal"], 0)
        self.assertNotIn("Engine", by_label)
        self.assertNotIn("Plugin", by_label)
        self.assertEqual(len(report["concepts"]), 1)
        self.assertIn("at least two", report["score"])

    def test_extracted_production_calls_survive_the_picker(self) -> None:
        graph = {
            "nodes": [
                {"id": "api", "label": "Client", "source_file": "dice/src/main/kotlin/com/example/Client.kt"},
                {"id": "hidden", "label": "Engine", "source_file": "dice/src/main/kotlin/com/example/Engine.kt"},
                {"id": "app", "label": "Main", "source_file": "dice/src/main/kotlin/com/example/app/Main.kt"},
                {"id": "demo", "label": "Demo", "source_file": "dice/src/main/kotlin/com/example/app/Demo.kt"},
                {"id": "third", "label": "Third", "source_file": "dice/dice/src/main/kotlin/com/example/app/Third.kt"},
                {"id": "tested", "label": "ClientTest", "source_file": "dice/src/test/kotlin/com/example/app/ClientTest.kt"},
                {"id": "guess", "label": "Guess", "source_file": "dice/src/main/kotlin/com/example/other/Guess.kt"},
                {"id": "sibling", "label": "Sibling", "source_file": "dice/src/main/kotlin/com/example/Sibling.kt"},
            ],
            "edges": [
                {"source": "app", "target": "api", "relation": "calls", "confidence": "EXTRACTED", "source_file": "dice/src/main/kotlin/com/example/app/Main.kt"},
                {"source": "demo", "target": "api", "relation": "calls", "source_file": "dice/src/main/kotlin/com/example/app/Demo.kt"},
                {"source": "third", "target": "api", "relation": "calls", "confidence": "EXTRACTED", "source_file": "dice/dice/src/main/kotlin/com/example/app/Third.kt"},
                {"source": "tested", "target": "api", "relation": "calls", "confidence": "EXTRACTED", "source_file": "dice/src/test/kotlin/com/example/app/ClientTest.kt"},
                {"source": "guess", "target": "api", "relation": "calls", "confidence": "INFERRED", "source_file": "dice/src/main/kotlin/com/example/other/Guess.kt"},
                {"source": "sibling", "target": "hidden", "relation": "calls", "confidence": "EXTRACTED", "source_file": "dice/src/main/kotlin/com/example/Sibling.kt"},
            ],
        }
        report = analyze_graphs([("graphify-out/dice/graphify-out/graph.json", graph)])
        by_label = {item["label"]: item for item in report["concepts"]}
        self.assertEqual(by_label["Client"]["score"], 3)
        self.assertEqual(
            by_label["Client"]["used_by"],
            [
                "dice/dice/src/main/kotlin/com/example/app/Demo.kt",
                "dice/dice/src/main/kotlin/com/example/app/Main.kt",
                "dice/dice/src/main/kotlin/com/example/app/Third.kt",
            ],
        )
        self.assertNotIn("Engine", by_label)

    def test_file_equals_ignores_formatting(self) -> None:
        indented = "\n    MATCH (n)\n    RETURN n\n"
        flat = "MATCH (n)\nRETURN n\n"
        wrong = "MATCH (n)\nRETURN m\n"
        self.assertTrue(same_text(indented, flat))
        self.assertFalse(same_text(flat, wrong))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pack_dir = root / "pack"
            pack_dir.mkdir()
            (pack_dir / "pack.json").write_text(
                json.dumps(
                    {
                        "domain": "notes",
                        "writer": "envelope",
                        "oracles": [{"type": "file_equals", "checks": "spec.checks"}],
                    }
                ),
                encoding="utf-8",
            )
            candidate = root / "candidate"
            (candidate / "known_good").mkdir(parents=True)
            (candidate / "known_good" / "answer.txt").write_text(flat, encoding="utf-8")
            (candidate / "candidate.json").write_text(
                json.dumps(
                    {
                        "domain": "notes",
                        "task_id": "fmt-1",
                        "split": "test",
                        "prompt": "Return the match.",
                        "spec": {
                            "checks": [
                                {"type": "file_equals", "path": "answer.txt", "expected_content": indented}
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            outcome = run_oracles(load_pack(pack_dir), load_candidate(candidate), candidate / "known_good")
            self.assertEqual(outcome.status, "pass", outcome.detail)
            (candidate / "known_good" / "answer.txt").write_text(wrong, encoding="utf-8")
            missed = run_oracles(load_pack(pack_dir), load_candidate(candidate), candidate / "known_good")
            self.assertEqual(missed.status, "fail")

    def test_cases_follow_concept_weight(self) -> None:
        concepts = [
            {"label": "Alpha", "source": "repo", "source_file": "a.java", "score": 9, "used_by": ["a.java", "b.java"]},
            {"label": "Beta", "source": "repo", "source_file": "b.java", "score": 4, "used_by": [f"f{i}.java" for i in range(5)]},
            {"label": "Gamma", "source": "repo", "source_file": "c.java", "score": 1, "used_by": ["only.java"]},
        ]
        plan = plan_cases(concepts, cases=10)
        self.assertEqual([row["examples"] for row in plan["rows"]], [6, 3, 1])
        self.assertEqual(sum(row["examples"] for row in plan["rows"]), 10)
        self.assertGreater(plan["rows"][0]["examples"], plan["rows"][1]["examples"])
        self.assertEqual(plan["rows"][0]["assigned"], 2)
        self.assertEqual(plan["rows"][1]["assigned"], 3)
        weighted = plan_cases(
            [
                {"label": "A", "source": "repo", "source_file": "a.java", "score": 75, "used_by": []},
                {"label": "B", "source": "repo", "source_file": "b.java", "score": 110, "used_by": []},
            ],
            cases=185,
        )
        self.assertEqual([row["examples"] for row in weighted["rows"]], [75, 110])

    def test_each_test_marker(self) -> None:
        markers = {
            "test/": "test/1.Unit/golden/GoldenModels.ts",
            "test/ integration": "test/2.Integration/MovieRepository.ts",
            "absolute test/": "/run/media/ubuntu/Shared/github/liberation-data/drivine/test/1.Unit/golden/GoldenModels.ts",
            "module test/": "sample/test/support/IssueWorld.ts",
            "src/integrationTest/": "lib/src/integrationTest/java/com/example/Flow.java",
            "src/testFixtures/": "lib/src/testFixtures/kotlin/com/example/Fixture.kt",
            "src/it/": "src/it/java/com/example/Flow.java",
            "*IT.java": "src/main/java/com/example/FlowIT.java",
            "*IT.kt": "src/main/kotlin/com/example/FlowIT.kt",
            "*ITCase.java": "src/main/java/com/example/FlowITCase.java",
            "__tests__/": "src/__tests__/widget.ts",
            "src/test/": "src/test/java/com/example/Helper.java",
            "src/commonTest/": "src/commonTest/kotlin/com/example/Helper.kt",
            "src/androidTest/": "src/androidTest/java/com/example/Helper.java",
            "src/jvmTest/": "src/jvmTest/kotlin/com/example/Helper.kt",
            "src/jsTest/": "src/jsTest/kotlin/com/example/Helper.kt",
            "src/iosTest/": "src/iosTest/kotlin/com/example/Helper.kt",
            "tests/": "tests/helper.py",
            "*Test.java": "src/main/java/com/example/WidgetTest.java",
            "*Test.kt": "src/main/kotlin/com/example/WidgetTest.kt",
            "*Test.kts": "src/main/kotlin/com/example/WidgetTest.kts",
            "*Tests.java": "src/main/java/com/example/WidgetTests.java",
            "*Tests.kt": "src/main/kotlin/com/example/WidgetTests.kt",
            ".spec.ts": "src/widget.spec.ts",
            ".test.ts": "src/widget.test.ts",
            ".spec.tsx": "src/widget.spec.tsx",
            ".test.tsx": "src/widget.test.tsx",
            ".spec.js": "src/widget.spec.js",
            ".test.js": "src/widget.test.js",
            "test_*.py": "pkg/test_widget.py",
            "*_test.py": "pkg/widget_test.py",
        }
        for marker, path in markers.items():
            with self.subTest(marker=marker):
                self.assertTrue(_is_test(path), path)

    def test_src_main_package_named_test_is_production(self) -> None:
        production = (
            "src/main/java/com/example/test/Widget.java",
            "module/src/main/kotlin/com/example/test/Widget.kt",
            "src/main/java/com/example/Wait.java",
            "src/main/java/com/example/Split.java",
            "src/item/Foo.java",
            "src/main/java/com/example/Widget.java",
            "src/testing/Foo.ts",
        )
        for path in production:
            with self.subTest(path=path):
                self.assertFalse(_is_test(path), path)

    def test_inferred_calls_do_not_count(self) -> None:
        graph = self._call_graph(
            "src/Client.kt",
            [
                ("src/app/Main.kt", "EXTRACTED"),
                ("src/app/Demo.kt", "EXTRACTED"),
                ("src/other/Guess.kt", "INFERRED"),
            ],
        )
        report = analyze_graphs([("graphify-out/repo/graphify-out/graph.json", graph)])
        client = self._concept(report, "Client")
        self.assertEqual(client["score"], 2)
        self.assertEqual(client["used_by"], ["repo/src/app/Demo.kt", "repo/src/app/Main.kt"])

    def test_test_files_do_not_count(self) -> None:
        graph = self._call_graph(
            "src/Client.ts",
            [
                ("src/app/Main.ts", "EXTRACTED"),
                ("src/app/Demo.ts", "EXTRACTED"),
                ("test/2.Integration/MovieRepository.ts", "EXTRACTED"),
            ],
        )
        report = analyze_graphs([("graphify-out/repo/graphify-out/graph.json", graph)])
        client = self._concept(report, "Client")
        self.assertEqual(client["score"], 2)
        self.assertEqual(client["used_by"], ["repo/src/app/Demo.ts", "repo/src/app/Main.ts"])

    def test_repo_named_module_doubles_a_source_root(self) -> None:
        graph = self._call_graph(
            "dice/src/main/kotlin/com/example/Client.kt",
            [
                ("dice/src/main/kotlin/com/example/app/Main.kt", "EXTRACTED"),
                ("dice/src/main/kotlin/com/example/app/Demo.kt", "EXTRACTED"),
            ],
        )
        report = analyze_graphs([("graphify-out/dice/graphify-out/graph.json", graph)])
        client = self._concept(report, "Client")
        self.assertEqual(client["score"], 2)
        self.assertEqual(
            client["used_by"],
            [
                "dice/dice/src/main/kotlin/com/example/app/Demo.kt",
                "dice/dice/src/main/kotlin/com/example/app/Main.kt",
            ],
        )
        self.assertEqual(report["qualify_ambiguous"], [])

    def test_sources_root_selects_the_repo_module_layout(self) -> None:
        kotlin = "class Client {\n    fun run(): String {\n        return \"ok\"\n    }\n}\n"
        graph_name = "graphify-out/drivine/graphify-out/graph.json"
        callers = ["drivine/src/app/Demo.kt", "drivine/src/app/Main.kt"]
        doubled = ["drivine/" + path for path in callers]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nested = root / "nested"
            self._write(nested / "drivine/drivine/src/Client.kt", kotlin)
            for path in doubled:
                self._write(nested / path, "")
            nested_report = analyze_graphs(
                [(graph_name, self._call_graph("drivine/src/Client.kt", [(path, "EXTRACTED") for path in callers]))],
                sources=nested,
            )
            self.assertEqual(self._concept(nested_report, "Client")["used_by"], doubled)
            self.assertEqual(nested_report["qualify_ambiguous"], [])

            flat = root / "flat"
            self._write(flat / "drivine/src/Client.kt", kotlin)
            for path in callers:
                self._write(flat / path, "")
            flat_report = analyze_graphs(
                [(graph_name, self._call_graph("src/Client.kt", [(path, "EXTRACTED") for path in callers]))],
                sources=flat,
            )
            self.assertEqual(self._concept(flat_report, "Client")["used_by"], callers)
            self.assertEqual(flat_report["qualify_ambiguous"], [])

            both = root / "both"
            self._write(both / "drivine/src/Client.kt", kotlin)
            for path in callers:
                self._write(both / path, "")
                self._write(both / "drivine" / path, "")
            both_report = analyze_graphs(
                [(graph_name, self._call_graph("src/Client.kt", [(path, "EXTRACTED") for path in callers]))],
                sources=both,
            )
            self.assertEqual(self._concept(both_report, "Client")["used_by"], doubled)
            self.assertEqual(
                {(item["relative"], item["reason"], item["chosen"]) for item in both_report["qualify_ambiguous"]},
                {(path, "both", "drivine/" + path) for path in callers},
            )

            neither = root / "neither"
            self._write(neither / "drivine/src/Client.kt", kotlin)
            neither_report = analyze_graphs(
                [(graph_name, self._call_graph("src/Client.kt", [(path, "EXTRACTED") for path in callers]))],
                sources=neither,
            )
            self.assertEqual(self._concept(neither_report, "Client")["used_by"], doubled)
            self.assertEqual(
                {(item["relative"], item["reason"], item["chosen"]) for item in neither_report["qualify_ambiguous"]},
                {(path, "neither", "drivine/" + path) for path in callers},
            )

    def test_strip_behind_module_counts_one_outside_caller(self) -> None:
        graph = {
            "nodes": [
                {"id": "b", "label": "B", "source_file": "library/src/main/kotlin/com/example/B.kt"},
                {"id": "a", "label": "A", "source_file": "module/src/main/kotlin/com/example/A.kt"},
                {"id": "c", "label": "C", "source_file": "other/src/main/kotlin/com/other/C.kt"},
            ],
            "edges": [
                {
                    "source": "a",
                    "target": "b",
                    "relation": "calls",
                    "confidence": "EXTRACTED",
                    "source_file": "module/src/main/kotlin/com/example/A.kt",
                },
                {
                    "source": "c",
                    "target": "b",
                    "relation": "calls",
                    "confidence": "EXTRACTED",
                    "source_file": "other/src/main/kotlin/com/other/C.kt",
                },
            ],
        }
        with patch("slm_test_gen.usage.REPEATED_USE", 1):
            report = analyze_graphs([("graphify-out/repo/graphify-out/graph.json", graph)])
        concept = self._concept(report, "B")
        self.assertEqual(concept["score"], 1)
        self.assertEqual(concept["internal"], 1)
        self.assertEqual(concept["used_by"], ["repo/other/src/main/kotlin/com/other/C.kt"])

    def _call_graph(self, concept: str, callers: list[tuple[str, str]]) -> dict:
        nodes = [
            {
                "id": "api",
                "label": "Client",
                "source_file": concept,
                "source_location": "L1",
            }
        ]
        edges = []
        for index, (path, confidence) in enumerate(callers):
            nodes.append({"id": f"c{index}", "label": f"Caller{index}", "source_file": path})
            edges.append(
                {
                    "source": f"c{index}",
                    "target": "api",
                    "relation": "calls",
                    "confidence": confidence,
                    "source_file": path,
                }
            )
        return {"nodes": nodes, "edges": edges}

    def _concept(self, report: dict, label: str) -> dict:
        return {item["label"]: item for item in report["concepts"]}[label]

    def _write(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def _copy_candidate(self, source: Path, dest: Path) -> None:
        import shutil

        shutil.copytree(source, dest)


if __name__ == "__main__":
    unittest.main()
