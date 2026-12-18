"""The local checker compiles and runs. A comment-only stub fails.

Upstream project runs are skipped unless SLM_UPSTREAM=1.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.oracles import _expand
from slm_test_gen.upstream_behavior import (
    _add_worktree,
    _remove_worktree,
    _run,
    _unlink_exact,
    local_client_exit,
    main,
    project_check,
    run_upstream,
)
import slm_test_gen.upstream_behavior as upstream

GOOD_RUN = """public class Answer {
    public int answer(Client client) {
        return client.run();
    }
}
"""

GOOD_NEW = """public class Answer {
    public int answer(Client client) {
        new Client();
        return 7;
    }
}
"""

STUB = """public class Answer {
    public int answer(Client client) {
        // client.run()
        return 7;
    }
}
"""

BROKEN = """public class Answer {
    public int answer(ClientBroken client) {
        return client.run();
    }
}
"""

VERBOSITY_GOOD = """package com.embabel.agent.core;

public class AnswerCaller {
    public boolean answer(Verbosity verbosity) {
        return verbosity.getDebug();
    }
}
"""

VERBOSITY_STUB = """package com.embabel.agent.core;

public class AnswerCaller {
    public boolean answer(Verbosity verbosity) {
        // verbosity.getDebug()
        return true;
    }
}
"""

VERBOSITY_TO_STRING = """package com.embabel.agent.core;

public class AnswerCaller {
    public boolean answer(Verbosity c) {
        c.toString();
        return true;
    }
}
"""

VERBOSITY_RENAMED = """package com.embabel.agent.core;

public class AnswerCaller {
    public boolean answer(NameBroken verbosity) {
        return verbosity.getDebug();
    }
}
"""

VERBOSITY_KOTLIN = """package com.embabel.agent.core

class AnswerCaller {
    fun answer(verbosity: Verbosity): Boolean = verbosity.debug
}
"""

VERBOSITY_KOTLIN_STUB = """package com.embabel.agent.core

class AnswerCaller {
    fun answer(verbosity: Verbosity): Boolean {
        // verbosity.debug
        return true
    }
}
"""

JVM_TYPE_GOOD = """public class AnswerCaller {
    public Object answer() {
        return new com.embabel.agent.core.JvmType("java.lang.String");
    }
}
"""

JVM_TYPE_STUB = """public class AnswerCaller {
    public Object answer() {
        // new com.embabel.agent.core.JvmType("java.lang.String")
        return null;
    }
}
"""

JVM_TYPE_RENAMED = """public class AnswerCaller {
    public Object answer() {
        return new com.embabel.agent.core.JvmTypeBroken("java.lang.String");
    }
}
"""

PARSE_GOOD = """import { parseExactIntegers } from "@/utils/ExactIntegers";

export function answer(text: string): unknown {
    return parseExactIntegers(text);
}
"""

PARSE_STUB = """export function answer(text: string): unknown {
    // parseExactIntegers(text)
    return 0;
}
"""

PARSE_RENAMED = """import { parseExactIntegers } from "@/utils/NameBroken";

export function answer(text: string): unknown {
    return parseExactIntegers(text);
}
"""

CLASS_GOOD = """import { ObjectUtils } from "@/utils/ObjectUtils";

export function answer(left: unknown, right: unknown): unknown {
    return ObjectUtils.deepEqual(left, right);
}
"""

CLASS_STUB = """export function answer(left: unknown, right: unknown): unknown {
    // ObjectUtils.deepEqual(left, right)
    return 0;
}
"""

CLASS_RENAMED = """import { ObjectUtils } from "@/utils/NameBroken";

export function answer(left: unknown, right: unknown): unknown {
    return ObjectUtils.deepEqual(left, right);
}
"""


class UpstreamBehaviorTest(unittest.TestCase):
    def test_local_checker_rejects_a_stub(self) -> None:
        self.assertEqual(local_client_exit(None), 1)
        self.assertEqual(local_client_exit(GOOD_RUN), 0)
        self.assertEqual(local_client_exit(GOOD_NEW), 0)
        self.assertEqual(local_client_exit(STUB), 2)
        self.assertEqual(local_client_exit(BROKEN), 1)


class ProjectCheckTest(unittest.TestCase):
    def setUp(self) -> None:
        self._embabel = upstream.EMBABEL_CHECKOUTS
        self._drivine = upstream.DRIVINE_ROOT
        self.root = Path(tempfile.mkdtemp(prefix="slm-check-"))
        embabel = self.root / "embabel"
        repo = embabel / "embabel-mini"
        module = repo / "api"
        (module / "src/main/java/com/ex").mkdir(parents=True)
        (module / "src/main/kotlin/com/ex").mkdir(parents=True)
        (repo / "pom.xml").write_text("<project></project>\n", encoding="utf-8")
        (module / "pom.xml").write_text("<project></project>\n", encoding="utf-8")
        (module / "src/main/java/com/ex/Foo.java").write_text(
            "package com.ex;\npublic class Foo { public int getN() { return 1; } }\n",
            encoding="utf-8",
        )
        (module / "src/main/java/com/ex/Kind.java").write_text(
            textwrap.dedent(
                """\
                package com.ex;
                public interface Port {}
                public enum Shade { A }
                public @interface Mark {}
                public record Pair(int n) {}
                public abstract class Idea {}
                """
            ),
            encoding="utf-8",
        )
        (module / "src/main/kotlin/com/ex/Kinds.kt").write_text(
            textwrap.dedent(
                """\
                package com.ex
                data class Verbosity(val debug: Boolean)
                enum class Delay { NONE }
                object Bucket
                annotation class Marked
                interface Gate
                fun topLevel() = 1
                abstract class Sketch
                sealed class Closed
                """
            ),
            encoding="utf-8",
        )
        drivine = self.root / "drivine"
        (drivine / "src/utils").mkdir(parents=True)
        (drivine / "tsconfig.json").write_text(
            '{"compilerOptions":{"baseUrl":"./","paths":{"@/*":["src/*"]}}}\n',
            encoding="utf-8",
        )
        (drivine / "src/utils/ExactIntegers.ts").write_text(
            "export function parseExactIntegers(text: string): unknown { return text; }\n"
            "export interface ReviverContext { source?: string }\n",
            encoding="utf-8",
        )
        (drivine / "src/utils/ObjectUtils.ts").write_text(
            "export class ObjectUtils { static deepEqual(a: unknown, b: unknown): boolean { return true; } }\n",
            encoding="utf-8",
        )
        (drivine / "src/utils/Kinds.ts").write_text(
            "export interface Port {}\nexport enum Color { A }\nexport type Id = string\nexport abstract class Idea {}\n",
            encoding="utf-8",
        )
        upstream.EMBABEL_CHECKOUTS = embabel
        upstream.DRIVINE_ROOT = drivine

    def tearDown(self) -> None:
        upstream.EMBABEL_CHECKOUTS = self._embabel
        upstream.DRIVINE_ROOT = self._drivine
        import shutil

        shutil.rmtree(self.root, ignore_errors=True)

    def test_a_class_returns_a_project_test_command(self) -> None:
        check = project_check(
            {
                "label": "Foo",
                "source": "embabel-mini",
                "source_file": "api/src/main/java/com/ex/Foo.java",
            },
            "caller/AnswerCaller.java",
        )
        self.assertIsNotNone(check)
        assert check is not None
        self.assertEqual(check["type"], "project_test")
        self.assertEqual(check["path"], "AnswerCaller.java")
        self.assertEqual(check["timeout_seconds"], 900)
        self.assertIn("--domain", check["argv"])
        self.assertIn("embabel", check["argv"])
        self.assertIn("--module", check["argv"])
        self.assertIn("api", check["argv"])
        self.assertIn("--label", check["argv"])
        self.assertIn("Foo", check["argv"])
        answer = check["argv"][check["argv"].index("--answer") + 1]
        self.assertEqual(answer, "{work}/AnswerCaller.java")
        expanded = _expand(check["argv"], Path("/task"), Path("/answers"), Path("/work"))
        self.assertIn("/work/AnswerCaller.java", expanded)

    def test_kotlin_data_class_and_typescript_exports_are_covered(self) -> None:
        data = project_check(
            {
                "label": "Verbosity",
                "source": "embabel-mini",
                "source_file": "api/src/main/kotlin/com/ex/Kinds.kt",
            },
            "Answer.kt",
        )
        function = project_check(
            {"label": "parseExactIntegers", "source": "drivine", "source_file": "src/utils/ExactIntegers.ts"},
            "answer.ts",
        )
        clazz = project_check(
            {"label": "ObjectUtils", "source": "drivine", "source_file": "src/utils/ObjectUtils.ts"},
            "answer.ts",
        )
        self.assertEqual(data["argv"][data["argv"].index("--module") + 1], "api")  # type: ignore[index]
        self.assertEqual(function["argv"][function["argv"].index("--module") + 1], "@/utils/ExactIntegers")  # type: ignore[index]
        self.assertEqual(clazz["argv"][clazz["argv"].index("--domain") + 1], "drivine")  # type: ignore[index]

    def test_uncovered_kinds_and_a_missing_module_return_none(self) -> None:
        kotlin = "api/src/main/kotlin/com/ex/Kinds.kt"
        java = "api/src/main/java/com/ex/Kind.java"
        for label in ("Delay", "Bucket", "Marked", "Gate", "topLevel", "Sketch", "Closed"):
            self.assertIsNone(
                project_check({"label": label, "source": "embabel-mini", "source_file": kotlin}, "A.java"),
                label,
            )
        for label in ("Port", "Shade", "Mark", "Pair", "Idea"):
            self.assertIsNone(
                project_check({"label": label, "source": "embabel-mini", "source_file": java}, "A.java"),
                label,
            )
        for label, path in (
            ("ReviverContext", "src/utils/ExactIntegers.ts"),
            ("Port", "src/utils/Kinds.ts"),
            ("Color", "src/utils/Kinds.ts"),
            ("Id", "src/utils/Kinds.ts"),
            ("Idea", "src/utils/Kinds.ts"),
        ):
            self.assertIsNone(project_check({"label": label, "source": "drivine", "source_file": path}, "A.ts"), label)
        self.assertIsNone(project_check({"label": "Foo", "source": "embabel-mini", "source_file": "missing/Foo.java"}, "A.java"))
        self.assertIsNone(project_check({"label": "Foo"}, "A.java"))
        self.assertIsNone(project_check({"label": "Foo", "source": "embabel-mini", "source_file": "api/src/main/java/com/ex/Foo.java"}, ""))

    def test_run_rejects_an_uncovered_concept_without_a_command(self) -> None:
        code = main(
            [
                "run",
                "--domain",
                "embabel",
                "--module",
                "api",
                "--label",
                "Delay",
                "--source-file",
                "api/src/main/kotlin/com/ex/Kinds.kt",
                "--answer",
                str(self.root / "missing.java"),
            ]
        )
        self.assertEqual(code, 2)

    def test_timeout_kills_the_process_group(self) -> None:
        token = "slm-kill-" + uuid.uuid4().hex
        script = (
            "import subprocess, sys, time\n"
            f"subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)  # {token}'])\n"
            f"time.sleep(120)  # {token}\n"
        )
        log = self.root / "timeout.log"
        code = _run([sys.executable, "-c", script], cwd=self.root, timeout=1, log_path=log)
        self.assertEqual(code, 124)
        time.sleep(0.2)
        self.assertFalse(_cmdline_has(token), _live_cmdlines(token))

    def test_unlink_exact_leaves_a_substring_neighbor(self) -> None:
        exact = self.root / "AnswerCaller.java"
        neighbor = self.root / "NotAnswerCaller.java"
        exact.write_text("exact\n", encoding="utf-8")
        neighbor.write_text("neighbor\n", encoding="utf-8")
        _unlink_exact(exact)
        self.assertFalse(exact.exists())
        self.assertTrue(neighbor.is_file())

    def test_worktree_is_removed(self) -> None:
        repo = self.root / "repo"
        repo.mkdir()
        env = os.environ.copy()
        subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
        (repo / "README").write_text("x\n", encoding="utf-8")
        subprocess.run(["git", "add", "README"], cwd=repo, check=True, capture_output=True)
        subprocess.run(
            ["git", "-c", "user.email=test@example.com", "-c", "user.name=Test", "commit", "-m", "init"],
            cwd=repo,
            check=True,
            capture_output=True,
            env=env,
        )
        worktree = _add_worktree(repo)
        self.assertIsNotNone(worktree)
        assert worktree is not None
        self.assertTrue(worktree.is_dir())
        _remove_worktree(repo, worktree)
        self.assertFalse(worktree.exists())
        listed = subprocess.run(["git", "-C", str(repo), "worktree", "list"], capture_output=True, text=True, check=True)
        self.assertNotIn(str(worktree), listed.stdout)
        status = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True, check=True)
        self.assertEqual(status.stdout, "")


def _cmdline_has(token: str) -> bool:
    return bool(_live_cmdlines(token))


def _live_cmdlines(token: str) -> list[str]:
    found = []
    proc = Path("/proc")
    if not proc.is_dir():
        return found
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        text = raw.replace(b"\x00", b" ").decode("utf-8", errors="replace")
        if token in text:
            found.append(text)
    return found


@unittest.skipUnless(os.environ.get("SLM_UPSTREAM") == "1", "set SLM_UPSTREAM=1 to run upstream project tests")
class UpstreamProjectTest(unittest.TestCase):
    def test_verbosity_method_call(self) -> None:
        row = {
            "label": "Verbosity",
            "source": "embabel-agent",
            "source_file": "embabel-agent-api/src/main/kotlin/com/embabel/agent/core/ProcessOptions.kt",
        }
        check = project_check(row, "AnswerCaller.java")
        self.assertIsNotNone(check)
        assert check is not None
        self.assertEqual(check["argv"][check["argv"].index("--module") + 1], "embabel-agent-api")
        self.assertIsNone(project_check({**row, "label": "Delay"}, "AnswerCaller.java"))
        self.assertIsNone(project_check({**row, "label": "LlmVerbosity"}, "AnswerCaller.java"))
        self.assertEqual(_jvm(row, VERBOSITY_GOOD), 0)
        self.assertEqual(_jvm(row, VERBOSITY_STUB), 2)
        self.assertEqual(_jvm(row, VERBOSITY_TO_STRING), 2)
        self.assertEqual(_jvm(row, VERBOSITY_RENAMED), 1)
        self.assertEqual(_jvm(row, VERBOSITY_KOTLIN, "AnswerCaller.kt"), 0)
        self.assertEqual(_jvm(row, VERBOSITY_KOTLIN_STUB, "AnswerCaller.kt"), 2)

    def test_jvm_type_construction(self) -> None:
        row = {
            "label": "JvmType",
            "source": "embabel-agent",
            "source_file": "embabel-agent-api/src/main/kotlin/com/embabel/agent/core/JvmType.kt",
        }
        self.assertEqual(project_check(row, "AnswerCaller.java")["type"], "project_test")  # type: ignore[index]
        self.assertEqual(_jvm(row, JVM_TYPE_GOOD), 0)
        self.assertEqual(_jvm(row, JVM_TYPE_STUB), 2)
        self.assertEqual(_jvm(row, JVM_TYPE_RENAMED), 1)

    def test_parse_exact_integers(self) -> None:
        row = {"label": "parseExactIntegers", "source": "drivine", "source_file": "src/utils/ExactIntegers.ts"}
        check = project_check(row, "answer.ts")
        self.assertEqual(check["argv"][check["argv"].index("--module") + 1], "@/utils/ExactIntegers")  # type: ignore[index]
        self.assertIsNone(project_check({**row, "label": "ReviverContext"}, "answer.ts"))
        self.assertEqual(_ts(row, PARSE_GOOD), 0)
        self.assertEqual(_ts(row, PARSE_STUB), 1)
        self.assertEqual(_ts(row, PARSE_RENAMED), 1)

    def test_object_utils_class(self) -> None:
        row = {"label": "ObjectUtils", "source": "drivine", "source_file": "src/utils/ObjectUtils.ts"}
        self.assertEqual(project_check(row, "answer.ts")["type"], "project_test")  # type: ignore[index]
        self.assertEqual(_ts(row, CLASS_GOOD), 0)
        self.assertEqual(_ts(row, CLASS_STUB), 1)
        self.assertEqual(_ts(row, CLASS_RENAMED), 1)


def _jvm(row: dict, source: str, name: str = "AnswerCaller.java") -> int:
    directory = Path(tempfile.mkdtemp(prefix="slm-answer-"))
    path = directory / name
    path.write_text(source, encoding="utf-8")
    try:
        return run_upstream(
            "embabel",
            "embabel-agent-api",
            str(row["label"]),
            str(row["source_file"]),
            path,
            log_path=Path("/tmp") / f"slm-proof-{row['label']}.log",
        )
    finally:
        import shutil

        shutil.rmtree(directory, ignore_errors=True)


def _ts(row: dict, source: str) -> int:
    directory = Path(tempfile.mkdtemp(prefix="slm-answer-"))
    path = directory / "answer.ts"
    path.write_text(source, encoding="utf-8")
    try:
        return run_upstream(
            "drivine",
            project_check(row, "answer.ts")["argv"][project_check(row, "answer.ts")["argv"].index("--module") + 1],  # type: ignore[index]
            str(row["label"]),
            str(row["source_file"]),
            path,
            log_path=Path("/tmp") / f"slm-proof-{row['label']}.log",
        )
    finally:
        import shutil

        shutil.rmtree(directory, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
