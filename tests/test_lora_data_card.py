"""Data card written beside each LoRA export."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.lora import export_lora, render_lora_card
from slm_test_gen.pack import load_pack


class LoraDataCardTest(unittest.TestCase):
    def test_renderer_counts_domains_length_and_five_samples(self) -> None:
        written = [
            {"instruction": "inst-1", "response": "a", "domain": "notes"},
            {"instruction": "inst-2", "response": "bbbb", "domain": "notes"},
            {"instruction": "inst-3", "response": "cc", "domain": "embabel"},
            {"instruction": "inst-4", "response": "ddddddddd", "domain": "embabel"},
            {"instruction": "inst-5", "response": "eee", "domain": ""},
            {"instruction": "inst-6", "response": "ffffffff"},
        ]
        rejected = [
            {"task_id": "rej-1", "reasons": ["unknown"]},
            {"task_id": "rej-2", "reasons": ["unknown"]},
        ]
        text = render_lora_card(written, rejected)
        self.assertIn("Written: 6 rows.", text)
        self.assertIn("Rejected: 2 rows.", text)
        self.assertIn("- notes: 2", text)
        self.assertIn("- embabel: 2", text)
        self.assertNotIn("- :", text)
        self.assertIn("Shortest response: 1 characters.", text)
        self.assertIn("Longest response: 9 characters.", text)
        self.assertIn("### Sample 1", text)
        self.assertIn("### Sample 2", text)
        self.assertIn("### Sample 3", text)
        self.assertIn("### Sample 4", text)
        self.assertIn("### Sample 5", text)
        self.assertNotIn("### Sample 6", text)
        self.assertIn("inst-1", text)
        self.assertIn("inst-5", text)
        self.assertNotIn("inst-6", text)
        self.assertLess(text.index("Input"), text.index("inst-1"))
        self.assertLess(text.index("inst-1"), text.index("Expected output"))
        self.assertIn("Input", text)
        self.assertIn("Expected output", text)

    def test_renderer_keeps_a_fenced_response(self) -> None:
        response = "```Answer.java\nclass A {}\n```"
        text = render_lora_card(
            [{"instruction": "Show A.", "response": response, "domain": "notes"}],
            [],
        )
        self.assertIn("Written: 1 row.", text)
        self.assertIn(response, text)
        self.assertLess(text.index("Expected output"), text.index(response))

    def test_renderer_says_zero_rows_when_nothing_was_written(self) -> None:
        text = render_lora_card([], [{"task_id": "skip", "reasons": ["known_good has no files"]}])
        self.assertIn("Written: 0 rows.", text)
        self.assertIn("Rejected: 1 row.", text)
        self.assertNotIn("Shortest response", text)
        self.assertNotIn("### Sample", text)

    def test_export_writes_a_card_for_one_row(self) -> None:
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
            answer = "public class Fresh { public int value() { return 1; } }\n"
            (row / "known_good" / "answer.java").write_text(answer, encoding="utf-8")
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
            report = export_lora(
                load_pack(pack),
                root / "rows",
                [],
                root / "rows.jsonl",
                formats=("instruct",),
                threshold=0.85,
                allow_empty_holdout=True,
            )
            self.assertEqual([item["id"] for item in report["written"]], ["fresh"])
            card = root / "rows.card.md"
            self.assertEqual(report["card"], str(card))
            self.assertTrue(card.is_file())
            text = card.read_text(encoding="utf-8")
            self.assertIn("Written: 1 row.", text)
            self.assertIn("Rejected: 0 rows.", text)
            self.assertIn("- notes: 1", text)
            self.assertIn("Show a caller of Fresh.", text)
            self.assertIn("public class Fresh", text)
            self.assertIn("Input", text)
            self.assertIn("Expected output", text)
            self.assertIn(f"Shortest response: {len(answer)} characters.", text)
            self.assertIn(f"Longest response: {len(answer)} characters.", text)

    def test_export_writes_a_card_when_no_rows_are_admitted(self) -> None:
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
            row = root / "rows" / "skip"
            row.mkdir(parents=True)
            (row / "candidate.json").write_text(
                json.dumps(
                    {
                        "domain": "notes",
                        "task_id": "skip",
                        "split": "training",
                        "source_pin": "temp",
                        "prompt": "Show a caller of Skip.",
                    }
                ),
                encoding="utf-8",
            )
            report = export_lora(
                load_pack(pack),
                root / "rows",
                [],
                root / "empty.jsonl",
                formats=("instruct",),
                threshold=0.85,
                allow_empty_holdout=True,
            )
            self.assertEqual(report["written"], [])
            self.assertTrue(report["rejected"])
            card = root / "empty.card.md"
            self.assertEqual(report["card"], str(card))
            self.assertTrue(card.is_file())
            text = card.read_text(encoding="utf-8")
            self.assertIn("Written: 0 rows.", text)


if __name__ == "__main__":
    unittest.main()
