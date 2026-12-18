"""A search hit is kept only when its sha is the fetched commit."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.spider.sha import hit_sha

VALID = "0123456789abcdef0123456789abcdef01234567"


class _Attributed:
    def __init__(self, sha: str) -> None:
        self.sha = sha


class SpiderShaTest(unittest.TestCase):
    def test_valid_sha_returned_unchanged(self) -> None:
        self.assertEqual(len(VALID), 40)
        hit = {"sha": VALID, "path": "app/Use.java"}
        self.assertIs(hit_sha(hit), VALID)
        repeated = "a" * 40
        zeros = "0" * 40
        self.assertIs(hit_sha({"sha": repeated}), repeated)
        self.assertIs(hit_sha({"sha": zeros}), zeros)

    def test_non_dict_raises(self) -> None:
        for hit in (None, [], VALID, 1, _Attributed(VALID), (("sha", VALID),)):
            with self.subTest(hit=type(hit).__name__):
                with self.assertRaises(ValueError):
                    hit_sha(hit)

    def test_missing_sha_raises(self) -> None:
        for hit in ({}, {"path": "app/Use.java"}, {"SHA": VALID}):
            with self.subTest(hit=hit):
                with self.assertRaises(ValueError):
                    hit_sha(hit)

    def test_non_string_sha_raises(self) -> None:
        for sha in (None, 123, VALID.encode(), ["a" * 40], True):
            with self.subTest(sha=type(sha).__name__):
                with self.assertRaises(ValueError):
                    hit_sha({"sha": sha})

    def test_short_sha_raises(self) -> None:
        short = "0123456789abcdef0123456789abcdef0123456"
        self.assertEqual(len(short), 39)
        for sha in ("abc", "", short):
            with self.subTest(sha=sha):
                with self.assertRaises(ValueError):
                    hit_sha({"sha": sha})

    def test_uppercase_sha_raises(self) -> None:
        mixed = "0123456789ABCDEF0123456789ABCDEF01234567"
        for sha in (mixed, "A" * 40, VALID[:-1] + "A"):
            with self.subTest(sha=sha):
                self.assertEqual(len(sha), 40)
                with self.assertRaises(ValueError):
                    hit_sha({"sha": sha})

    def test_newline_raises(self) -> None:
        for sha in (VALID + "\n", VALID[:20] + "\n" + VALID[20:], "\n", "a" * 39 + "\n"):
            with self.subTest(sha=repr(sha)):
                with self.assertRaises(ValueError):
                    hit_sha({"sha": sha})

    def test_carriage_return_raises(self) -> None:
        for sha in (VALID + "\r", "\r", VALID[:10] + "\r" + VALID[10:], "b" * 39 + "\r"):
            with self.subTest(sha=repr(sha)):
                with self.assertRaises(ValueError):
                    hit_sha({"sha": sha})

    def test_nul_raises(self) -> None:
        for sha in (VALID + "\x00", "\x00", VALID[:10] + "\x00" + VALID[10:], "c" * 39 + "\x00"):
            with self.subTest(sha=repr(sha)):
                with self.assertRaises(ValueError):
                    hit_sha({"sha": sha})

    def test_long_and_non_hex_raise(self) -> None:
        long_sha = VALID + "a"
        non_hex = VALID[:-1] + "g"
        self.assertEqual(len(long_sha), 41)
        self.assertEqual(len(non_hex), 40)
        for sha in (long_sha, non_hex, " " + VALID, VALID + " ", "\t"):
            with self.subTest(sha=repr(sha)):
                with self.assertRaises(ValueError):
                    hit_sha({"sha": sha})

    def test_invalid_hit_raises_before_any_file_is_written(self) -> None:
        hits: tuple[object, ...] = (
            None,
            _Attributed(VALID),
            {},
            {"sha": None},
            {"sha": 123},
            {"sha": VALID.encode()},
            {"sha": "abc"},
            {"sha": ""},
            {"sha": "A" * 40},
            {"sha": VALID[:-1] + "A"},
            {"sha": VALID + "\n"},
            {"sha": "\n"},
            {"sha": "a" * 39 + "\n"},
            {"sha": VALID + "\r"},
            {"sha": "\r"},
            {"sha": VALID + "\x00"},
            {"sha": "\x00"},
            {"sha": VALID + "a"},
            {"sha": VALID[:-1] + "g"},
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
                                        hit_sha(hit)
                            self.assertIs(hit_sha({"sha": VALID}), VALID)
            self.assertEqual(set(root.rglob("*")), before)
            self.assertEqual(list(root.iterdir()), [])

    def test_module_does_not_import_candidates_or_write(self) -> None:
        source = (ROOT / "src" / "slm_test_gen" / "spider" / "sha.py").read_text(encoding="utf-8")
        self.assertNotIn("candidates", source)
        self.assertNotIn("write_text", source)
        self.assertNotIn("write_bytes", source)
        self.assertNotIn("subprocess", source)
        self.assertNotIn("os.system", source)
        self.assertNotIn("Popen", source)
        self.assertNotIn("open(", source)


if __name__ == "__main__":
    unittest.main()
