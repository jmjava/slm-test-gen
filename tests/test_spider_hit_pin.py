"""A search hit pin pairs the fetched sha with a relative path."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.spider.hit_pin import hit_pin

VALID = "0123456789abcdef0123456789abcdef01234567"


class SpiderHitPinTest(unittest.TestCase):
    def test_valid_hit_returns_sha_and_path(self) -> None:
        path = "src/App.java"
        hit = {"sha": VALID, "path": path}
        pinned = hit_pin(hit)
        self.assertEqual(pinned, {"sha": VALID, "path": path})
        self.assertIs(pinned["sha"], VALID)
        self.assertIs(pinned["path"], path)
        dotted = "src/foo..bar/App.java"
        nested = hit_pin({"sha": VALID, "path": dotted})
        self.assertEqual(nested, {"sha": VALID, "path": dotted})
        self.assertIs(nested["path"], dotted)
        current = "src/./App.java"
        kept = hit_pin({"sha": VALID, "path": current})
        self.assertIs(kept["path"], current)

    def test_sha_comes_from_hit_sha(self) -> None:
        hit = {"sha": VALID, "path": "src/App.java"}
        sentinel = "fedcba9876543210fedcba9876543210fedcba98"
        with patch("slm_test_gen.spider.hit_pin.hit_sha", return_value=sentinel) as mocked:
            pinned = hit_pin(hit)
        mocked.assert_called_once_with(hit)
        self.assertIs(pinned["sha"], sentinel)
        self.assertIs(pinned["path"], hit["path"])

    def test_missing_path_raises(self) -> None:
        for hit in ({"sha": VALID}, {"sha": VALID, "file": "src/App.java"}):
            with self.subTest(hit=hit):
                with self.assertRaises(ValueError):
                    hit_pin(hit)

    def test_non_string_path_raises(self) -> None:
        for path in (None, 1, b"src/App.java", ["src/App.java"], True, Path("src/App.java")):
            with self.subTest(path=type(path).__name__):
                with self.assertRaises(ValueError):
                    hit_pin({"sha": VALID, "path": path})

    def test_empty_path_raises(self) -> None:
        with self.assertRaises(ValueError):
            hit_pin({"sha": VALID, "path": ""})

    def test_absolute_path_raises(self) -> None:
        for path in ("/src/App.java", "/App.java", "//server/share/App.java", "C:/src/App.java"):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    hit_pin({"sha": VALID, "path": path})

    def test_newline_raises(self) -> None:
        for path in ("src/App.java\n", "src/\nApp.java", "\n", "src/App.java\nextra"):
            with self.subTest(path=repr(path)):
                with self.assertRaises(ValueError):
                    hit_pin({"sha": VALID, "path": path})

    def test_carriage_return_raises(self) -> None:
        for path in ("src/App.java\r", "\r", "src/\rApp.java"):
            with self.subTest(path=repr(path)):
                with self.assertRaises(ValueError):
                    hit_pin({"sha": VALID, "path": path})

    def test_nul_raises(self) -> None:
        for path in ("src/App.java\x00", "\x00", "src/\x00App.java"):
            with self.subTest(path=repr(path)):
                with self.assertRaises(ValueError):
                    hit_pin({"sha": VALID, "path": path})

    def test_backslash_raises(self) -> None:
        for path in ("src\\App.java", "\\src\\App.java", "src/App.java\\"):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    hit_pin({"sha": VALID, "path": path})

    def test_dot_dot_segment_raises(self) -> None:
        for path in ("..", "../src/App.java", "src/../App.java", "src/..", "src/foo/../../App.java"):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    hit_pin({"sha": VALID, "path": path})

    def test_invalid_sha_raises(self) -> None:
        for hit in (None, [], {"path": "src/App.java"}, {"sha": "abc", "path": "src/App.java"}):
            with self.subTest(hit=repr(hit)):
                with self.assertRaises(ValueError):
                    hit_pin(hit)

    def test_invalid_hit_raises_before_any_file_is_written(self) -> None:
        hits: tuple[object, ...] = (
            None,
            {"path": "src/App.java"},
            {"sha": VALID},
            {"sha": VALID, "path": ""},
            {"sha": VALID, "path": "/src/App.java"},
            {"sha": VALID, "path": "src/App.java\n"},
            {"sha": VALID, "path": "src/App.java\r"},
            {"sha": VALID, "path": "src/App.java\x00"},
            {"sha": VALID, "path": "src\\App.java"},
            {"sha": VALID, "path": "../src/App.java"},
            {"sha": "abc", "path": "src/App.java"},
        )

        def opened(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("file was opened")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            before = set(root.rglob("*"))
            with patch("builtins.open", side_effect=opened):
                with patch("pathlib.Path.write_text", side_effect=AssertionError("file was written")):
                    with patch("pathlib.Path.write_bytes", side_effect=AssertionError("file was written")):
                        with patch("pathlib.Path.mkdir", side_effect=AssertionError("directory was created")):
                            for hit in hits:
                                with self.subTest(hit=repr(hit)):
                                    with self.assertRaises(ValueError):
                                        hit_pin(hit)
                            pinned = hit_pin({"sha": VALID, "path": "src/App.java"})
                            self.assertEqual(pinned, {"sha": VALID, "path": "src/App.java"})
            self.assertEqual(set(root.rglob("*")), before)
            self.assertEqual(list(root.iterdir()), [])

    def test_module_calls_hit_sha_and_does_not_write(self) -> None:
        source = (ROOT / "src" / "slm_test_gen" / "spider" / "hit_pin.py").read_text(encoding="utf-8")
        self.assertIn("from slm_test_gen.spider.sha import hit_sha", source)
        self.assertIn("hit_sha(", source)
        self.assertNotIn("write_text", source)
        self.assertNotIn("write_bytes", source)
        self.assertNotIn("subprocess", source)
        self.assertNotIn("os.system", source)
        self.assertNotIn("Popen", source)
        self.assertNotIn("open(", source)
        self.assertNotIn("candidates", source)


if __name__ == "__main__":
    unittest.main()
