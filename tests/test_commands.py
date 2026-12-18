"""Command and error paths for split, cases, and the Graphify client."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.cli import main
from slm_test_gen.graphify import (
    FixtureGraphClient,
    QueryHit,
    SubprocessGraphClient,
    cited_files,
    commands,
    parse_hit,
)
from slm_test_gen.split import (
    assign_split,
    break_token,
    build_manifest,
    exam_texts,
    render_manifest,
    training_too_close,
    write_exam_tasks,
)

JAVA = "public class Client {\n    public void run() { return; }\n}\n"


class CommandTest(unittest.TestCase):
    def test_cli_rejects_bad_arguments(self) -> None:
        pack = str(ROOT / "packs/embabel")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(main(["admit", "--pack", pack, "--corpus", str(root / "c"), "--out", str(root / "o"), "--threshold", "0"]), 2)
            self.assertEqual(main(["discover", "--pack", pack, "--source-root", str(root), "--train-root", str(root), "--out", str(root / "d"), "--depth", "0"]), 2)
            self.assertEqual(main(["discover", "--pack", pack, "--source-root", str(root), "--train-root", str(root), "--out", str(root / "d"), "--budget", "0"]), 2)
            self.assertEqual(main(["lora", "--pack", pack, "--candidates", str(root / "missing"), "--holdout", str(root / "h"), "--out", str(root / "rows.jsonl")]), 2)
            usage = root / "usage.json"
            usage.write_text("{}\n", encoding="utf-8")
            self.assertEqual(
                main(["lora", "--pack", pack, "--candidates", str(root), "--holdout", str(root / "h"), "--out", str(root / "rows.jsonl"), "--usage", str(usage), "--max-repeat", "0", "--allow-empty-holdout"]),
                2,
            )
            usage.write_text("[]\n", encoding="utf-8")
            (root / "holdout.json").write_text("{}\n", encoding="utf-8")
            self.assertEqual(
                main(["lora", "--pack", pack, "--candidates", str(ROOT / "examples/training/drivine"), "--holdout", str(root / "holdout.json"), "--out", str(root / "rows.jsonl"), "--usage", str(usage), "--allow-empty-holdout"]),
                2,
            )
            manifest = root / "manifest.json"
            manifest.write_text("{}\n", encoding="utf-8")
            self.assertEqual(
                main(["lora", "--pack", pack, "--candidates", str(ROOT / "examples/training/drivine"), "--holdout", str(root / "holdout.json"), "--out", str(root / "rows.jsonl"), "--exam-manifest", str(manifest), "--allow-empty-holdout"]),
                2,
            )
            manifest.write_text("[]\n", encoding="utf-8")
            self.assertEqual(
                main(["lora", "--pack", pack, "--candidates", str(ROOT / "examples/training/drivine"), "--holdout", str(root / "holdout.json"), "--out", str(root / "rows.jsonl"), "--exam-manifest", str(manifest), "--sources", str(root), "--allow-empty-holdout"]),
                2,
            )
            self.assertEqual(main(["cases", "--usage", str(usage), "--out", str(root / "cases.json"), "--cases", "4"]), 2)
            usage.write_text('{"concepts": []}\n', encoding="utf-8")
            self.assertEqual(main(["split", "--usage", str(usage), "--out", str(root / "split.json"), "--max-repeat", "0"]), 2)
            self.assertEqual(
                main(["split", "--usage", str(usage), "--out", str(root / "split.json"), "--tasks", str(root / "tasks")]),
                2,
            )
            self.assertEqual(
                main(["split", "--usage", str(usage), "--out", str(root / "split.json"), "--train-tasks", str(root / "train")]),
                2,
            )
            usage.write_text("[]\n", encoding="utf-8")
            self.assertEqual(main(["split", "--usage", str(usage), "--out", str(root / "split.json")]), 2)
            self.assertEqual(main(["admit", "--pack", pack, "--corpus", str(root / "c"), "--out", str(root / "o"), "--allow-empty-corpus"]), 2)
            self.assertEqual(main(["packs", "--dir", str(root / "empty-packs")]), 1)

    def test_discover_without_a_fixture_reports_a_missing_client(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code = main(
                [
                    "discover",
                    "--pack",
                    str(ROOT / "packs/embabel"),
                    "--source-root",
                    str(root),
                    "--train-root",
                    str(root),
                    "--out",
                    str(root / "out"),
                    "--graphify",
                    str(root / "missing-graphify"),
                ]
            )
            self.assertEqual(code, 2)

    def test_split_and_cases_commands_write_their_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            java = root / "alpha" / "src" / "Client.java"
            caller_a = root / "alpha" / "src" / "A.java"
            caller_b = root / "alpha" / "src" / "B.java"
            java.parent.mkdir(parents=True)
            java.write_text(JAVA, encoding="utf-8")
            caller_a.write_text(
                "public class A {\n"
                "    public void go() {\n"
                "        Client made = new Client();\n"
                "        made.run();\n"
                "    }\n"
                "}\n",
                encoding="utf-8",
            )
            caller_b.write_text(
                "public class B {\n"
                "    public int go(Client client) {\n"
                "        int marker = 17;\n"
                "        String note = \"training-caller-marker\";\n"
                "        client.run();\n"
                "        return marker;\n"
                "    }\n"
                "}\n",
                encoding="utf-8",
            )
            usage = root / "usage.json"
            usage.write_text(
                json.dumps(
                    {
                        "concepts": [
                            {
                                "label": "Client",
                                "source": "alpha",
                                "source_file": "src/Client.java",
                                "source_location": "L1",
                                "score": 4,
                                "used_by": ["alpha/src/A.java", "alpha/src/B.java"],
                            },
                            {
                                "label": "require",
                                "source": "alpha",
                                "source_file": "github/dco.yml",
                                "score": 9,
                                "used_by": ["alpha/src/A.java", "alpha/src/B.java"],
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            split_out = root / "split.json"
            code = main(
                [
                    "split",
                    "--usage",
                    str(usage),
                    "--out",
                    str(split_out),
                    "--sources",
                    str(root),
                    "--tasks",
                    str(root / "tasks"),
                    "--domain",
                    "notes",
                ]
            )
            self.assertEqual(code, 0)
            manifest = json.loads(split_out.read_text(encoding="utf-8"))
            self.assertEqual(manifest["distinct_exam_files"], 1)
            self.assertEqual(manifest["distinct_train_files"], 1)
            self.assertTrue((root / "tasks" / "exam-1" / "candidate.json").is_file())
            self.assertIn("Client", (split_out.with_suffix(".md")).read_text(encoding="utf-8"))
            self.assertNotIn("require", manifest["concepts"][0]["label"])

            cases_out = root / "cases.json"
            code = main(["cases", "--usage", str(usage), "--out", str(cases_out), "--cases", "10", "--concepts", "1"])
            self.assertEqual(code, 0)
            plan = json.loads(cases_out.read_text(encoding="utf-8"))
            self.assertEqual(plan["cases"], 10)
            self.assertIn("10 test cases", cases_out.with_suffix(".md").read_text(encoding="utf-8"))

    def test_lora_reads_an_exam_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pack = root / "pack"
            pack.mkdir()
            (pack / "pack.json").write_text(
                json.dumps(
                    {
                        "domain": "notes",
                        "writer": "envelope",
                        "oracles": [{"type": "command", "argv_field": "spec.oracle_argv"}],
                    }
                ),
                encoding="utf-8",
            )
            row = root / "rows" / "fresh"
            (row / "known_good").mkdir(parents=True)
            (row / "known_good" / "answer.java").write_text("public class Fresh { public int value() { return 1; } }\n", encoding="utf-8")
            (row / "candidate.json").write_text(
                json.dumps(
                    {
                        "domain": "notes",
                        "task_id": "fresh",
                        "split": "training",
                        "source_pin": "temp",
                        "prompt": "Show a caller of Fresh.",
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
            exam = root / "alpha" / "src" / "Client.java"
            exam.parent.mkdir(parents=True)
            exam.write_text(JAVA, encoding="utf-8")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"exam_files": ["alpha/src/Client.java"]}), encoding="utf-8")
            (root / "holdout.json").write_text("", encoding="utf-8")
            code = main(
                [
                    "lora",
                    "--pack",
                    str(pack),
                    "--candidates",
                    str(root / "rows"),
                    "--holdout",
                    str(root / "holdout.json"),
                    "--out",
                    str(root / "rows.jsonl"),
                    "--format",
                    "messages",
                    "--allow-empty-holdout",
                    "--exam-manifest",
                    str(manifest),
                    "--sources",
                    str(root),
                ]
            )
            self.assertEqual(code, 0)
            self.assertIn("fresh", (root / "rows.jsonl").read_text(encoding="utf-8"))
            listed = json.loads((root / "rows.written.json").read_text(encoding="utf-8"))
            self.assertEqual(listed["messages"][0]["id"], "fresh")

    def test_admit_reads_a_candidates_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidate = root / "cand"
            (candidate / "known_good").mkdir(parents=True)
            (candidate / "known_bad").mkdir()
            (candidate / "known_good" / "answer.txt").write_text("ok\n", encoding="utf-8")
            (candidate / "known_bad" / "answer.txt").write_text("no\n", encoding="utf-8")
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
            pack = root / "pack"
            pack.mkdir()
            (pack / "pack.json").write_text(
                json.dumps({"domain": "notes", "writer": "envelope", "oracles": [{"type": "file_equals", "checks": "spec.checks"}]}),
                encoding="utf-8",
            )
            corpus = root / "corpus"
            corpus.mkdir()
            (corpus / "other.txt").write_text("A note about something unrelated.\n", encoding="utf-8")
            code = main(
                [
                    "admit",
                    "--pack",
                    str(pack),
                    "--candidate",
                    str(candidate),
                    "--candidates",
                    str(root),
                    "--corpus",
                    str(corpus),
                    "--out",
                    str(root / "holdout"),
                ]
            )
            self.assertEqual(code, 0)

    def test_module_entry_point_lists_packs(self) -> None:
        env = dict(**{key: value for key, value in __import__("os").environ.items()})
        env["PYTHONPATH"] = str(ROOT / "src")
        completed = subprocess.run(
            [sys.executable, str(ROOT / "src/slm_test_gen/cli.py"), "packs", "--dir", str(ROOT / "packs")],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0)
        self.assertIn("embabel", completed.stdout)

    def test_graphify_client_parses_hits_and_rejects_a_bad_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "src" / "A.java"
            source.parent.mkdir()
            source.write_text("class A {}\n", encoding="utf-8")
            payload = '{"source_files": ["src/A.java"], "query_text": "see src/A.java", "matched": true}\n'
            with patch("slm_test_gen.graphify.subprocess.run") as run:
                run.return_value = CompletedProcess(args=[], returncode=0, stdout=payload, stderr="")
                client = SubprocessGraphClient("python")
                hit = client.query(root, "actions", 20, 2)
                client.query(root, "actions", 20, 2)
                self.assertEqual(hit.source_files, ("src/A.java",))
                self.assertEqual(run.call_count, 3)
                cli = SubprocessGraphClient("cli", binary="graphify")
                cli.query(root, "actions", 20, 2)
                self.assertEqual(run.call_args.kwargs["cwd"], root.resolve())
            with patch("slm_test_gen.graphify.subprocess.run", side_effect=FileNotFoundError()):
                with self.assertRaises(RuntimeError):
                    SubprocessGraphClient("cli").query(root, "actions", 20, 2)
            with patch("slm_test_gen.graphify.subprocess.run") as run:
                run.return_value = CompletedProcess(args=["graphify"], returncode=2, stdout="", stderr="extract failed")
                with self.assertRaises(RuntimeError):
                    SubprocessGraphClient("cli").query(root, "actions", 20, 2)
        with self.assertRaises(ValueError):
            commands("nope", root=Path("."), question="q", budget=1, depth=1)
        with self.assertRaises(ValueError):
            SubprocessGraphClient("nope")
        broken = parse_hit("{not-json\n")
        self.assertEqual(broken.source_files, ())
        self.assertTrue(broken.matched)
        self.assertFalse(parse_hit("").matched)
        plain = parse_hit("a citation without json")
        self.assertTrue(plain.matched)
        self.assertEqual(plain.source_files, ())
        missed = parse_hit('{"source_files": [], "matched": false, "query_text": ""}\n')
        self.assertFalse(missed.matched)

    def test_cited_files_keep_project_paths_and_drop_escapes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kept = root / "src" / "A.java"
            kept.parent.mkdir()
            kept.write_text("class A {}\n", encoding="utf-8")
            outside = root.parent / "outside.java"
            hit = QueryHit(
                query_text=f"see {kept} and src/Missing.java",
                source_files=(str(kept), str(outside), "../secret.java", "", "src/A.java"),
                matched=True,
            )
            found, dropped = cited_files(root, hit)
            self.assertIn("src/A.java", found)
            self.assertTrue(dropped)

    def test_fixture_rejects_an_unknown_side(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            other = root / "other"
            other.mkdir()
            client = FixtureGraphClient(root, root / "train", {"source": []})
            (root / "train").mkdir()
            with self.assertRaises(ValueError):
                client.query(other, "q", 1, 1)

    def test_split_edges_keep_the_exam_answer_out(self) -> None:
        plan = assign_split(
            [
                {"label": "Heavy", "score": 10, "used_by": ["b/B.java", "b/X.java"]},
                {"label": "Light", "score": 2, "used_by": ["a/A.java", "b/B.java"]},
                {"label": "Once", "score": 1, "used_by": ["only/One.java"]},
                "skip-me",
            ]
        )
        light = next(row for row in plan["concepts"] if row["label"] == "Light")
        self.assertIn("b/B.java", light["exam_files"])
        self.assertIn("a/A.java", light["train_files"])
        once = next(row for row in plan["concepts"] if row["label"] == "Once")
        self.assertFalse(once["on_exam"])

        rendered = render_manifest(
            {
                "distinct_exam_files": 1,
                "distinct_train_files": 1,
                "usage_weights": {"a/A.java": 2},
                "concepts": [light],
            }
        )
        self.assertTrue(rendered.startswith("# Frozen split"))
        self.assertIn("Usage weight is recorded for each training file.", rendered)
        self.assertIn("| a/A.java | 2 |", rendered)
        self.assertEqual(break_token("123 456"), "123 456\nbroken\n")
        with patch("slm_test_gen.split.same_text", return_value=True):
            self.assertTrue(break_token("Alpha").endswith("\nbroken\n"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            leaked = write_exam_tasks(
                {"concepts": [{"label": "Client", "exam_files": ["missing.java"], "train_files": []}, {"label": "Skip", "exam_files": []}]},
                root,
                root / "tasks",
            )
            self.assertEqual(leaked, [])
            body = root / "alpha" / "Client.txt"
            body.parent.mkdir()
            body.write_text("Client\n", encoding="utf-8")
            self.assertEqual(
                write_exam_tasks(
                    {"concepts": [{"label": "Client", "exam_files": ["alpha/Client.txt"], "train_files": ["alpha/Other.txt"]}]},
                    root,
                    root / "tasks",
                ),
                [],
            )
            texts = exam_texts({"exam_files": ["alpha/Client.txt", "alpha/Missing.txt"]}, root)
            self.assertEqual(texts, [("alpha/Client.txt", "Client\n")])
            self.assertEqual(training_too_close("Client\n", texts), "alpha/Client.txt")
            self.assertEqual(training_too_close("public class Other { int value; }\n", texts), "")

            java = root / "alpha" / "src" / "Client.java"
            java.parent.mkdir(parents=True)
            java.write_text(JAVA, encoding="utf-8")
            manifest = build_manifest(
                [
                    {
                        "label": "Client",
                        "source": "alpha",
                        "source_file": "src/Client.java",
                        "source_location": "L1",
                        "score": 2,
                        "used_by": ["alpha/src/A.java", "alpha/src/B.java"],
                    },
                    {"label": "Once", "score": 1, "used_by": ["alpha/src/A.java"]},
                ],
                sources=root,
            )
            self.assertEqual([row["label"] for row in manifest["concepts"]], ["Client"])
