"""Training candidates collected from import-qualified caller search."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.pack import load_candidate
from slm_test_gen.spider import collect_candidates, import_terms, require_search_term, search_query

INSTRUCTION = "Show a caller that imports com.embabel.agent."
JAVA_SOURCE = "import com.embabel.agent.Agent;\nclass Use {}\n"
OTHER_SOURCE = "import com.embabel.agent.Action;\nclass Other {}\n"


class SpiderCandidatesTest(unittest.TestCase):
    def test_terms_are_import_lines(self) -> None:
        java = import_terms("com.embabel.agent", "java")
        kotlin = import_terms("com.embabel.agent", "Kotlin")
        python = import_terms("drivine", "python")
        self.assertEqual(java, ("import com.embabel.agent",))
        self.assertEqual(kotlin, ("import com.embabel.agent",))
        self.assertEqual(python, ("from drivine", "import drivine"))
        for term in java + kotlin + python:
            self.assertNotEqual(term, "Agent")
            self.assertNotEqual(term, "drivine")
        kotlin_query = search_query("com.embabel.agent", "kotlin", "embabel/embabel-agent")
        self.assertIn('"import com.embabel.agent"', kotlin_query)
        self.assertIn("-repo:embabel/embabel-agent", kotlin_query)
        self.assertIn("language:Kotlin", kotlin_query)

    def test_unsafe_term_raises(self) -> None:
        samples = (
            None,
            1,
            "Agent",
            "import com.foo\n",
            "import com.foo\r",
            "import com.foo\x00",
            'import com.foo"bar',
        )
        for term in samples:
            with self.assertRaises(ValueError):
                require_search_term(term)

    def test_unsafe_library_raises_before_search(self) -> None:
        libraries = (
            None,
            1,
            "com.embabel.agent\n",
            "com.embabel.agent\r",
            "com.embabel.agent\x00",
            'com.embabel"agent',
        )
        for library in libraries:
            seen: list[str] = []

            def runner(query: str, recorded: list[str] = seen) -> list[object]:
                recorded.append(query)
                return []

            with self.assertRaises(ValueError):
                collect_candidates(
                    library,
                    "java",
                    "embabel/embabel-agent",
                    INSTRUCTION,
                    runner,
                    Path("unused"),
                )
            self.assertEqual(seen, [])

    def test_runner_records_import_term_and_excluded_repository(self) -> None:
        seen: list[str] = []

        def runner(query: str) -> list[object]:
            seen.append(query)
            return []

        with patch("subprocess.run", side_effect=AssertionError("shell")):
            with tempfile.TemporaryDirectory() as tmp:
                collect_candidates(
                    "com.embabel.agent",
                    "java",
                    "embabel/embabel-agent",
                    INSTRUCTION,
                    runner,
                    Path(tmp),
                )
        self.assertEqual(len(seen), 1)
        query = seen[0]
        self.assertIn('"import com.embabel.agent"', query)
        self.assertIn("-repo:embabel/embabel-agent", query)
        self.assertIn("language:Java", query)
        self.assertNotIn('"Agent"', query)

    def test_python_query_uses_from_or_import(self) -> None:
        seen: list[str] = []
        source = "from drivine import Person\n"

        def runner(query: str) -> list[dict[str, str]]:
            seen.append(query)
            return [{"path": "app/use.py", "source": source, "repository": "acme/app"}]

        with tempfile.TemporaryDirectory() as tmp:
            written = collect_candidates(
                "drivine",
                "python",
                "acme/drivine",
                "Show a caller of drivine.",
                runner,
                Path(tmp),
            )
            answer = (written[0] / "known_good" / "answer.txt").read_text(encoding="utf-8")
        self.assertEqual(len(seen), 1)
        self.assertIn('"from drivine"', seen[0])
        self.assertIn('"import drivine"', seen[0])
        self.assertIn("-repo:acme/drivine", seen[0])
        self.assertIn("language:Python", seen[0])
        self.assertNotIn('"drivine"', seen[0])
        self.assertEqual(answer, source)

    def test_accepted_hits_become_training_candidates(self) -> None:
        hits = [
            {"path": "acme/widget/src/Use.java", "source": JAVA_SOURCE, "repository": "acme/widget"},
            {"path": "other/app/src/Other.java", "source": OTHER_SOURCE, "repository": "other/app"},
            {"path": "src/Own.java", "source": JAVA_SOURCE, "repository": "embabel/embabel-agent"},
            {
                "path": "embabel/embabel-agent/src/Own.java",
                "source": JAVA_SOURCE,
                "repository": "elsewhere/lib",
            },
            {"path": "acme/widget/src/Missing.java", "repository": "acme/widget"},
        ]

        def runner(_query: str) -> list[object]:
            return hits

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            written = collect_candidates(
                "com.embabel.agent",
                "java",
                "embabel/embabel-agent",
                INSTRUCTION,
                runner,
                root,
            )
            self.assertEqual([path.name for path in written], ["caller-1", "caller-2"])
            for dest, hit in zip(written, hits[:2], strict=True):
                payload = json.loads((dest / "candidate.json").read_text(encoding="utf-8"))
                self.assertEqual(payload["split"], "training")
                self.assertEqual(payload["instruction"], INSTRUCTION)
                self.assertEqual(payload["prompt"], INSTRUCTION)
                self.assertEqual(payload["source_pin"], hit["path"])
                answer = (dest / "known_good" / "answer.txt").read_text(encoding="utf-8")
                self.assertEqual(answer, hit["source"])
                self.assertFalse((dest / "known_bad").exists())
                loaded = load_candidate(dest)
                self.assertEqual(loaded.split, "training")
                self.assertEqual(loaded.prompt, INSTRUCTION)
                self.assertEqual(loaded.source_pin, hit["path"])
            self.assertEqual(list(root.rglob("*.jsonl")), [])
            self.assertEqual(list(root.rglob("usage-train.jsonl")), [])

    def test_spider_source_does_not_shell_out(self) -> None:
        text = "\n".join(
            path.read_text(encoding="utf-8")
            for path in (ROOT / "src" / "slm_test_gen" / "spider").glob("*.py")
        )
        self.assertNotIn("subprocess", text)
        self.assertNotIn("os.system", text)
        self.assertNotIn("Popen", text)
