"""Split passes a project check into both task writers."""

from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from slm_test_gen.cli import _split
from slm_test_gen.upstream_behavior import project_check as real_project_check

_CLIENT = "public class Client {\n    public void run() { return; }\n}\n"
_CALLER_A = (
    "public class A {\n"
    "    public void go() {\n"
    "        Client made = new Client();\n"
    "        made.run();\n"
    "    }\n"
    "}\n"
)
_CALLER_B = (
    "public class B {\n"
    "    public int go(Client client) {\n"
    "        int marker = 17;\n"
    "        String note = \"training-caller-marker\";\n"
    "        client.run();\n"
    "        return marker;\n"
    "    }\n"
    "}\n"
)
_HOOK = {"type": "project_test", "path": "answer.txt", "argv": ["fake-hook"]}


class SplitProjectCheckTest(unittest.TestCase):
    def test_command_path_uses_the_real_project_check(self) -> None:
        self.assertIs(_split.__kwdefaults__["project_check"], real_project_check)

    def test_fake_hook_appends_the_check_after_uses_concept(self) -> None:
        seen: list[str] = []

        def fake(row: dict, rel: str) -> dict:
            self.assertEqual(row["label"], "Client")
            seen.append(rel)
            return dict(_HOOK)

        payloads = self._split_with(fake)
        self.assertEqual(sorted(seen), ["alpha/src/A.java", "alpha/src/B.java"])
        for payload in payloads:
            checks = payload["spec"]["checks"]
            self.assertEqual(checks[0]["type"], "uses_concept")
            self.assertEqual(checks[0]["label"], "Client")
            self.assertEqual(checks[1], _HOOK)
            self.assertEqual(len(checks), 2)
            self.assertEqual(payload["discovery"]["behavior_test"], "configured")

    def test_fake_hook_returning_none_leaves_behavior_test_not_configured(self) -> None:
        seen: list[str] = []

        def fake(row: dict, rel: str) -> None:
            self.assertEqual(row["label"], "Client")
            seen.append(rel)
            return None

        payloads = self._split_with(fake)
        self.assertEqual(sorted(seen), ["alpha/src/A.java", "alpha/src/B.java"])
        for payload in payloads:
            checks = payload["spec"]["checks"]
            self.assertEqual(checks[0]["type"], "uses_concept")
            self.assertEqual(len(checks), 1)
            self.assertEqual(payload["discovery"]["behavior_test"], "not_configured")

    def _split_with(self, hook: Callable[[dict, str], dict | None]) -> list[dict]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write(root / "alpha" / "src" / "Client.java", _CLIENT)
            self._write(root / "alpha" / "src" / "A.java", _CALLER_A)
            self._write(root / "alpha" / "src" / "B.java", _CALLER_B)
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
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            args = argparse.Namespace(
                usage=usage,
                out=root / "split.json",
                sources=root,
                corpus=None,
                tasks=root / "exam",
                train_tasks=root / "train",
                domain="notes",
                max_repeat=8,
            )
            with self._blocked():
                code = _split(args, project_check=hook)
            self.assertEqual(code, 0)
            paths = (
                root / "exam" / "exam-1" / "candidate.json",
                root / "train" / "train-1" / "candidate.json",
            )
            payloads = []
            for path in paths:
                self.assertTrue(path.is_file(), path)
                payloads.append(json.loads(path.read_text(encoding="utf-8")))
            return payloads

    def _blocked(self) -> ExitStack:
        def refuse_subprocess(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("this test must not run a subprocess")

        def refuse_project_check(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("this test must not call the real project_check")

        stack = ExitStack()
        stack.enter_context(
            patch.multiple(
                "subprocess",
                run=refuse_subprocess,
                Popen=refuse_subprocess,
                call=refuse_subprocess,
                check_call=refuse_subprocess,
                check_output=refuse_subprocess,
            )
        )
        stack.enter_context(patch("slm_test_gen.upstream_behavior.project_check", refuse_project_check))
        stack.enter_context(patch("slm_test_gen.cli.project_check", refuse_project_check))
        return stack

    def _write(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
