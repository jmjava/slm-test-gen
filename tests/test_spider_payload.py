"""A training payload pins the commit sha and keeps the path beside it."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.spider.payload import pin_payload

VALID = "0123456789abcdef0123456789abcdef01234567"


class SpiderPayloadTest(unittest.TestCase):
    def test_valid_hit_puts_sha_on_source_pin(self) -> None:
        path = "src/App.java"
        hit = {"sha": VALID, "path": path}
        instruction = "Explain the caller."
        payload = pin_payload(hit, instruction)
        self.assertEqual(
            payload,
            {
                "source_pin": VALID,
                "source_path": path,
                "split": "training",
                "instruction": instruction,
                "prompt": instruction,
            },
        )
        self.assertIs(payload["source_pin"], VALID)
        self.assertIs(payload["source_path"], path)
        self.assertIs(payload["instruction"], instruction)
        self.assertIs(payload["prompt"], instruction)
        self.assertNotEqual(payload["source_pin"], payload["source_path"])
        self.assertEqual(payload["split"], "training")

    def test_source_pin_comes_from_hit_pin(self) -> None:
        hit = {"sha": VALID, "path": "src/App.java"}
        sentinel = "fedcba9876543210fedcba9876543210fedcba98"
        pinned_path = "src/Other.java"
        with patch(
            "slm_test_gen.spider.payload.hit_pin",
            return_value={"sha": sentinel, "path": pinned_path},
        ) as mocked:
            payload = pin_payload(hit, "Explain the caller.")
        mocked.assert_called_once_with(hit)
        self.assertIs(payload["source_pin"], sentinel)
        self.assertIs(payload["source_path"], pinned_path)
        self.assertNotEqual(payload["source_pin"], hit["sha"])
        self.assertNotEqual(payload["source_pin"], hit["path"])

    def test_blank_instruction_raises_before_hit_pin(self) -> None:
        hit = {"sha": VALID, "path": "src/App.java"}
        for instruction in ("", " ", "\t", "\n", "\r", "  \n  ", None, 1, b"Explain", ["Explain"]):
            with self.subTest(instruction=repr(instruction)):
                with patch("slm_test_gen.spider.payload.hit_pin") as mocked:
                    with self.assertRaises(ValueError) as caught:
                        pin_payload(hit, instruction)
                    self.assertEqual(str(caught.exception), "instruction must be a non-empty string")
                    mocked.assert_not_called()

    def test_padded_instruction_is_kept(self) -> None:
        path = "src/App.java"
        hit = {"sha": VALID, "path": path}
        instruction = "  Explain the caller.  "
        with patch(
            "slm_test_gen.spider.payload.hit_pin",
            return_value={"sha": VALID, "path": path},
        ) as mocked:
            payload = pin_payload(hit, instruction)
        mocked.assert_called_once_with(hit)
        self.assertIs(payload["instruction"], instruction)
        self.assertIs(payload["prompt"], instruction)

    def test_does_not_write_a_file(self) -> None:
        hit = {"sha": VALID, "path": "src/App.java"}

        def opened(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("file was opened")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            before = set(root.rglob("*"))
            with patch("builtins.open", side_effect=opened):
                with patch("pathlib.Path.write_text", side_effect=AssertionError("file was written")):
                    with patch("pathlib.Path.write_bytes", side_effect=AssertionError("file was written")):
                        with patch("pathlib.Path.mkdir", side_effect=AssertionError("directory was created")):
                            payload = pin_payload(hit, "Explain the caller.")
                            self.assertEqual(payload["source_pin"], VALID)
                            self.assertEqual(payload["source_path"], "src/App.java")
                            with self.assertRaises(ValueError):
                                pin_payload(hit, "")
                            with self.assertRaises(ValueError):
                                pin_payload({"path": "src/App.java"}, "Explain the caller.")
            self.assertEqual(set(root.rglob("*")), before)
            self.assertEqual(list(root.rglob("usage-train.jsonl")), [])
            self.assertEqual(list(root.iterdir()), [])

    def test_module_calls_hit_pin_and_does_not_write(self) -> None:
        source = (ROOT / "src" / "slm_test_gen" / "spider" / "payload.py").read_text(encoding="utf-8")
        self.assertIn("from slm_test_gen.spider.hit_pin import hit_pin", source)
        self.assertIn("hit_pin(", source)
        self.assertNotIn("write_text", source)
        self.assertNotIn("write_bytes", source)
        self.assertNotIn("subprocess", source)
        self.assertNotIn("os.system", source)
        self.assertNotIn("Popen", source)
        self.assertNotIn("open(", source)
        self.assertNotIn("usage-train.jsonl", source)
        self.assertNotIn("candidates", source)
        self.assertNotIn("hit_sha", source)


if __name__ == "__main__":
    unittest.main()
