"""The call check and the near-copy check are one judge."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from slm_test_gen.judge import extract_answer
from slm_test_gen.oracles import judge_answer, run_oracles
from slm_test_gen.pack import load_candidate, load_pack
from slm_test_gen.syntax import answer_uses

ROOT = Path(__file__).resolve().parents[1]

USED = """public class Use {
    public void go(Client client) {
        client.run();
    }
}
"""

IDLE = """public class Idle {
    public void go(Client client) {
        return;
    }
}
"""

COMMENT = """public class Note {
    public void go() {
        // new Client()
        return;
    }
}
"""

DIFFERENT = """public class Worker {
    public int perform(Client service, int times) {
        int total = 0;
        for (int index = 0; index < times; index = index + 1) {
            service.run();
            total = total + index;
        }
        return total;
    }
}
"""


class JudgeTests(unittest.TestCase):
    def test_typed_receiver_passes_answer_uses(self) -> None:
        self.assertTrue(answer_uses(USED, ".java", "Client"))

    def test_unused_parameter_fails_answer_uses(self) -> None:
        self.assertFalse(answer_uses(IDLE, ".java", "Client"))

    def test_comment_only_mention_fails_answer_uses(self) -> None:
        self.assertFalse(answer_uses(COMMENT, ".java", "Client"))

    def test_judge_answer_rejects_a_near_copy_of_training(self) -> None:
        self.assertEqual(
            judge_answer(USED, ".java", "Client", [USED]),
            "near-copy of a training caller",
        )

    def test_judge_answer_accepts_a_different_caller(self) -> None:
        self.assertTrue(answer_uses(DIFFERENT, ".java", "Client"))
        self.assertEqual(judge_answer(DIFFERENT, ".java", "Client", [USED]), "")

    def test_judge_module_exit_codes(self) -> None:
        # The previous contract wrote a bare reason, or nothing, and used exit 1
        # for a bad payload. Stdout is now one JSON line, and a bad payload is exit 2.
        passed = _judge({"source": USED, "suffix": ".java", "label": "Client", "training": []})
        self.assertEqual(passed.returncode, 0)
        self.assertEqual(passed.stdout, '{"verdict":"pass"}\n')
        self.assertNotIn("Traceback", passed.stderr)

        mentioned = _judge({"source": COMMENT, "suffix": ".java", "label": "Client", "training": []})
        self.assertEqual(mentioned.returncode, 1)
        self.assertEqual(mentioned.stdout, '{"verdict":"fail","reason":"does not call Client"}\n')
        self.assertNotIn("Traceback", mentioned.stderr)

        copied = _judge({"source": USED, "suffix": ".java", "label": "Client", "training": [USED]})
        self.assertEqual(copied.returncode, 1)
        self.assertEqual(
            copied.stdout,
            '{"verdict":"fail","reason":"near-copy of a training caller"}\n',
        )

    def test_fenced_answer_is_judged_on_the_first_block(self) -> None:
        fenced = "The caller is Client, but the block is idle.\n```java\n" + IDLE + "```\n```java\n" + USED + "```\n"
        self.assertEqual(extract_answer(fenced), IDLE.strip())
        self.assertEqual(judge_answer(fenced, ".java", "Client", []), "does not call Client")
        passed = "```java\n" + USED + "```\n"
        self.assertEqual(judge_answer(passed, ".java", "Client", []), "")
        self.assertEqual(
            judge_answer(passed, ".java", "Client", [USED]),
            "near-copy of a training caller",
        )
        self.assertEqual(extract_answer("\n  " + USED + "\n"), USED.strip())

        proc = _judge({"source": passed, "suffix": ".java", "label": "Client", "training": []})
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(proc.stdout, '{"verdict":"pass"}\n')

    def test_invalid_json_exits_2(self) -> None:
        broken = _judge_raw("{")
        self.assertEqual(broken.returncode, 2)
        self.assertIn("Traceback", broken.stderr)
        self.assertEqual(broken.stdout.count("\n"), 1)
        payload = json.loads(broken.stdout)
        self.assertEqual(payload["verdict"], "error")
        self.assertTrue(payload["reason"])

        empty = _judge_raw("")
        self.assertEqual(empty.returncode, 2)
        self.assertEqual(json.loads(empty.stdout)["verdict"], "error")

    def test_bad_or_missing_fields_exit_2(self) -> None:
        missing = _judge({"suffix": ".java", "training": []})
        self.assertEqual(missing.returncode, 2)
        self.assertEqual(
            missing.stdout,
            '{"verdict":"error","reason":"judge payload requires source, suffix, label, and training"}\n',
        )
        self.assertEqual(missing.stderr, "")

        not_object = _judge_raw("[1]")
        self.assertEqual(not_object.returncode, 2)
        self.assertEqual(
            not_object.stdout,
            '{"verdict":"error","reason":"judge payload must be an object"}\n',
        )

        bad_training = _judge({"source": USED, "suffix": ".java", "label": "Client", "training": [1]})
        self.assertEqual(bad_training.returncode, 2)
        self.assertIn("training", json.loads(bad_training.stdout)["reason"])

    def test_project_test_runs_later_checks_and_stops_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = root / "exam-1"
            answer = task / "known_good"
            answer.mkdir(parents=True)
            (answer / "answer.txt").write_text("new Client()\n", encoding="utf-8")
            pack = _pack(root)
            later = {
                "type": "file_equals",
                "path": "answer.txt",
                "expected_content": "not the answer",
            }
            _write_candidate(task, [
                {"type": "project_test", "path": "answer.txt", "argv": [sys.executable, "-c", "raise SystemExit(0)"]},
                later,
            ])
            failed = run_oracles(pack, load_candidate(task), answer)
            self.assertEqual(failed.status, "fail", failed.detail)
            self.assertIn("does not equal", failed.detail)

            _write_candidate(task, [
                {"type": "project_test", "path": "answer.txt", "argv": [sys.executable, "-c", "raise SystemExit(3)"]},
                later,
            ])
            stopped = run_oracles(pack, load_candidate(task), answer)
            self.assertEqual(stopped.status, "fail", stopped.detail)
            self.assertIn("command exit 3", stopped.detail)
            self.assertNotIn("does not equal", stopped.detail)

            _write_candidate(task, [
                {"type": "project_test", "path": "answer.txt", "argv": [sys.executable, "-c", "raise SystemExit(0)"]},
                {"type": "file_equals", "path": "answer.txt", "expected_content": "new Client()\n"},
            ])
            passed = run_oracles(pack, load_candidate(task), answer)
            self.assertEqual(passed.status, "pass", passed.detail)


def _pack(root: Path):
    pack_dir = root / "pack"
    pack_dir.mkdir(exist_ok=True)
    (pack_dir / "pack.json").write_text(
        json.dumps({"domain": "notes", "writer": "envelope", "oracles": [{"type": "file_equals", "checks": "spec.checks"}]}),
        encoding="utf-8",
    )
    return load_pack(pack_dir)


def _write_candidate(task: Path, checks: list) -> None:
    (task / "candidate.json").write_text(
        json.dumps({
            "domain": "notes",
            "task_id": "exam-1",
            "split": "test",
            "prompt": "Write a caller of Client.",
            "spec": {"checks": checks},
        }),
        encoding="utf-8",
    )


def _judge(payload: dict) -> subprocess.CompletedProcess[str]:
    return _judge_raw(json.dumps(payload))


def _judge_raw(payload: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = "src"
    return subprocess.run(
        [sys.executable, "-m", "slm_test_gen.judge"],
        input=payload,
        text=True,
        capture_output=True,
        cwd=ROOT,
        env=env,
        check=False,
    )
