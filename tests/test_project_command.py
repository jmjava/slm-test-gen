"""A project command compiles and runs. The exit code is the result."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from slm_test_gen.project_test import run_project_command, run_project_steps

CLIENT = """public class Client {
    public static int calls;
    public void run() {
        calls++;
    }
}
"""

CALLER_TEST = """public class CallerTest {
    public static void main(String[] args) {
        Client.calls = 0;
        new Answer().go(new Client());
        if (Client.calls != 1) {
            System.exit(2);
        }
    }
}
"""

GOOD = """public class Answer {
    public void go(Client client) {
        client.run();
    }
}
"""

STUB = """public class Answer {
    public void go(Client client) {
        // client.run()
    }
}
"""

RENAMED = """public class Answer {
    public void go(NameBroken client) {
        client.run();
    }
}
"""


class ProjectCommandTest(unittest.TestCase):
    def test_missing_program_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = run_project_command(["slm-test-gen-missing-program"], cwd=Path(tmp), timeout=5)
        self.assertEqual(result.exit_code, 127)

    def test_answer_compiles_and_the_behavior_test_distinguishes_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            source = project / "src"
            source.mkdir()
            (source / "Client.java").write_text(CLIENT, encoding="utf-8")
            (source / "CallerTest.java").write_text(CALLER_TEST, encoding="utf-8")
            (project / "out").mkdir()
            missing = run_project_steps(
                [["javac", "-d", "out", "src/Client.java", "src/CallerTest.java"]],
                cwd=project,
                timeout=30,
            )
            self.assertNotEqual(missing.exit_code, 0)

            (source / "Answer.java").write_text(GOOD, encoding="utf-8")
            passed = run_project_steps(
                [
                    ["javac", "-d", "out", "src/Client.java", "src/CallerTest.java", "src/Answer.java"],
                    ["java", "-cp", "out", "CallerTest"],
                ],
                cwd=project,
                timeout=30,
            )
            self.assertEqual(passed.exit_code, 0)

            (source / "Answer.java").write_text(STUB, encoding="utf-8")
            stub = run_project_steps(
                [
                    ["javac", "-d", "out", "src/Client.java", "src/CallerTest.java", "src/Answer.java"],
                    ["java", "-cp", "out", "CallerTest"],
                ],
                cwd=project,
                timeout=30,
            )
            self.assertEqual(stub.exit_code, 2)

            (source / "Answer.java").write_text(RENAMED, encoding="utf-8")
            renamed = run_project_steps(
                [
                    ["javac", "-d", "out", "src/Client.java", "src/CallerTest.java", "src/Answer.java"],
                    ["java", "-cp", "out", "CallerTest"],
                ],
                cwd=project,
                timeout=30,
            )
            self.assertNotEqual(renamed.exit_code, 0)
            self.assertNotEqual(renamed.exit_code, 2)


if __name__ == "__main__":
    unittest.main()
