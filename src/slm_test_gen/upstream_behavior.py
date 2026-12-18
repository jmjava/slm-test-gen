"""Execute an answer so a comment-only stub fails.

The local checker compiles ``Client`` and ``Check`` with javac, then runs
``Check``. ``run`` returns 7. The constructor and ``run`` both increment a
counter, and ``Check`` reads that counter after the answer returns. A
constant return does not move the counter. This module does not search the
answer text, and it does not set behavior_test to configured.

``project_check`` returns a ``project_test`` command only for a concept kind
the generic harness has been shown to fail on a stub. The command is
``python -m slm_test_gen.upstream_behavior run`` with placeholders
``_expand`` already replaces (``{work}/<answer file name>``).

Covered, and a check is returned:

- A top-level Java or Kotlin class that is not abstract, sealed, inner, an
  enum, an annotation, a record, or a value class. A final Kotlin data class
  is this kind. The harness mocks it with Mockito's inline mock maker and
  passes when a method declared by the concept or a supertype other than
  ``Object`` was invoked, or when ``mockConstruction`` saw a construction.
- An exported top-level TypeScript function.
- An exported top-level TypeScript class.

``project_check`` returns ``None`` for Kotlin top-level functions, objects,
annotations, enums, interfaces, abstract classes, and sealed classes; for
Java interfaces, enums, annotations, records, abstract classes, and methods;
for TypeScript interfaces, type aliases, enums, abstract classes, and
declarations that are not exported; and when the Maven module or the
TypeScript path mapping cannot be resolved.

The JVM runner compiles the answer against the upstream module classpath.
That classpath is resolved once per module pom with
``mvn -q -pl <module> -DincludeScope=test dependency:build-classpath
-Dmdep.outputFile=...`` (test scope so Mockito is on it) plus the module's
``target/classes``, and cached under ``/tmp``. A generated main finds each
method of the answer class, passes a Mockito mock for a parameter whose type
is the concept and a mock or a default for every other parameter, and wraps
the calls in ``Mockito.mockConstruction(Concept.class)``. ``mockConstruction``
uses the default inline maker; passing ``mock-maker-inline`` again makes
Mockito reject the construction mock. ``c.toString()`` does not count.
Object methods do not count. A Kotlin answer is compiled with the embeddable
Kotlin 2.2.21 compiler from the local Maven repository.

The TypeScript runner generates a Jest spec that ``jest.mock``s the
concept's module (Jest automock), imports the answer, calls each exported
function, and fails unless that concept's mock recorded a call. It runs
``npm test -- <spec>``. ``DRIVINE_TEST_CONTAINERS_STARTED`` is set so
Drivine's global setup does not start databases.

Writes go to ``/tmp`` or to a ``git worktree add --detach`` directory under
``/tmp``. The shared checkout is not a cwd and is not written. Each run has
its own worktree, answer name, and harness name. On a timeout the process
group started with ``start_new_session`` is killed with ``killpg`` before
any file is removed. Cleanup unlinks only the paths this run created, then
``git worktree remove --force`` and ``git worktree prune``.

One ``SLM_UPSTREAM=1`` run, after the fast tests, recorded:

- Embabel ``Verbosity`` (final Kotlin data class, method call): good 0,
  comment stub 2, ``c.toString()`` 2, renamed concept 1. A Kotlin
  answer that reads ``verbosity.debug`` is 0, and the same answer with
  that read commented out is 2.
- Embabel ``JvmType`` (public ``JvmType(String)`` constructor): good 0,
  comment stub 2, renamed concept 1.
- Drivine ``parseExactIntegers``: good 0, comment stub 1, renamed module 1.
- Drivine class ``ObjectUtils``: good 0, comment stub 1, renamed module 1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

from slm_test_gen.project_test import run_project_command

EMBABEL_CHECKOUTS = Path("/run/media/ubuntu/Shared/github/embabel")
DRIVINE_ROOT = Path("/run/media/ubuntu/Shared/github/liberation-data/drivine")
TIMEOUT_SECONDS = 900
_TMP = Path("/tmp")
_CP_CACHE = _TMP / "slm-upstream-cp"

_MODIFIERS = {
    "public",
    "private",
    "protected",
    "static",
    "final",
    "abstract",
    "sealed",
    "open",
    "inner",
    "data",
    "value",
    "internal",
    "expect",
    "actual",
    "override",
    "suspend",
    "inline",
    "companion",
    "lateinit",
    "const",
    "external",
    "operator",
    "infix",
    "annotation",
    "enum",
    "export",
    "default",
    "async",
    "declare",
    "readonly",
    "non-sealed",
    "strictfp",
}
_DECL_WORDS = ("function", "class", "interface", "enum", "object", "fun", "record", "type", "annotation")
_DECL_RE = re.compile(
    r"(?P<prefix>(?:(?:" + "|".join(sorted(_MODIFIERS, key=len, reverse=True)) + r")\s+|@\w+(?:\([^)]*\))?\s+)*)"
    r"(?<![\w.])(?P<kw>function|class|interface|enum|object|fun|record|type|annotation)(?!\w)\s+"
    r"(?:class\s+)?(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
)
_KOTLINC_JARS = (
    "org/jetbrains/kotlin/kotlin-compiler-embeddable/2.2.21/kotlin-compiler-embeddable-2.2.21.jar",
    "org/jetbrains/kotlin/kotlin-stdlib/2.2.21/kotlin-stdlib-2.2.21.jar",
    "org/jetbrains/kotlin/kotlin-script-runtime/2.2.21/kotlin-script-runtime-2.2.21.jar",
    "org/jetbrains/kotlin/kotlin-reflect/2.2.21/kotlin-reflect-2.2.21.jar",
    "org/jetbrains/kotlin/kotlin-daemon-embeddable/2.2.21/kotlin-daemon-embeddable-2.2.21.jar",
    "org/jetbrains/kotlinx/kotlinx-coroutines-core-jvm/1.8.0/kotlinx-coroutines-core-jvm-1.8.0.jar",
    "org/jetbrains/annotations/13.0/annotations-13.0.jar",
)

_HARNESS = """\
import java.lang.reflect.Constructor;
import java.lang.reflect.Method;
import java.lang.reflect.Modifier;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.mockito.MockMakers;
import org.mockito.MockedConstruction;
import org.mockito.Mockito;
import org.mockito.invocation.Invocation;

public final class CLASSNAME {
    public static void main(String[] args) throws Exception {
        if (args.length < 2) {
            System.exit(2);
        }
        Class<?> concept = Class.forName(args[0]);
        List<Object> mocks = new ArrayList<>();
        int made;
        try (MockedConstruction<?> built = Mockito.mockConstruction(concept)) {
            for (int i = 1; i < args.length; i++) {
                exercise(Class.forName(args[i]), concept, mocks);
            }
            made = built.constructed().size();
        }
        int calls = 0;
        for (Object mock : mocks) {
            if (!Mockito.mockingDetails(mock).isMock()) {
                continue;
            }
            for (Invocation inv : Mockito.mockingDetails(mock).getInvocations()) {
                if (counts(inv.getMethod(), concept)) {
                    calls++;
                }
            }
        }
        System.err.println("calls=" + calls + " constructions=" + made);
        if (calls == 0 && made == 0) {
            System.exit(2);
        }
    }

    private static void exercise(Class<?> answer, Class<?> concept, List<Object> mocks) {
        Object instance = instance(answer, concept, mocks);
        for (Method method : answer.getDeclaredMethods()) {
            if (method.isSynthetic() || method.isBridge()) {
                continue;
            }
            Object[] values = new Object[method.getParameterCount()];
            for (int i = 0; i < values.length; i++) {
                values[i] = valueFor(method.getParameterTypes()[i], concept, mocks);
            }
            method.setAccessible(true);
            boolean isStatic = Modifier.isStatic(method.getModifiers());
            if (!isStatic && instance == null) {
                continue;
            }
            try {
                method.invoke(isStatic ? null : instance, values);
            } catch (Throwable ignored) {
            }
        }
    }

    private static Object instance(Class<?> type, Class<?> concept, List<Object> mocks) {
        Constructor<?>[] ctors = type.getDeclaredConstructors();
        Arrays.sort(ctors, (a, b) -> Integer.compare(a.getParameterCount(), b.getParameterCount()));
        for (Constructor<?> ctor : ctors) {
            ctor.setAccessible(true);
            Object[] args = new Object[ctor.getParameterCount()];
            for (int i = 0; i < args.length; i++) {
                args[i] = valueFor(ctor.getParameterTypes()[i], concept, mocks);
            }
            try {
                return ctor.newInstance(args);
            } catch (Throwable ignored) {
            }
        }
        return null;
    }

    private static Object valueFor(Class<?> type, Class<?> concept, List<Object> mocks) {
        if (type == concept || concept.getName().equals(type.getName())) {
            Object mock = Mockito.mock(concept, Mockito.withSettings().mockMaker(MockMakers.INLINE));
            mocks.add(mock);
            return mock;
        }
        if (type == boolean.class || type == Boolean.class) return false;
        if (type == byte.class || type == Byte.class) return (byte) 0;
        if (type == short.class || type == Short.class) return (short) 0;
        if (type == int.class || type == Integer.class) return 0;
        if (type == long.class || type == Long.class) return 0L;
        if (type == float.class || type == Float.class) return 0f;
        if (type == double.class || type == Double.class) return 0d;
        if (type == char.class || type == Character.class) return '\\0';
        if (type == String.class) return "";
        if (type.isArray()) return java.lang.reflect.Array.newInstance(type.getComponentType(), 0);
        if (type.isEnum()) {
            Object[] constants = type.getEnumConstants();
            return constants != null && constants.length > 0 ? constants[0] : null;
        }
        try {
            return Mockito.mock(type, Mockito.withSettings().mockMaker(MockMakers.INLINE));
        } catch (Throwable ignored) {
            return null;
        }
    }

    private static boolean counts(Method invoked, Class<?> concept) {
        return !objectMethod(invoked) && declaredOn(concept, invoked);
    }

    private static boolean objectMethod(Method invoked) {
        for (Method method : Object.class.getMethods()) {
            if (method.getName().equals(invoked.getName())
                    && Arrays.equals(method.getParameterTypes(), invoked.getParameterTypes())) {
                return true;
            }
        }
        return false;
    }

    private static boolean declaredOn(Class<?> type, Method invoked) {
        Class<?> cursor = type;
        while (cursor != null && cursor != Object.class) {
            for (Method method : cursor.getDeclaredMethods()) {
                if (method.getName().equals(invoked.getName())
                        && Arrays.equals(method.getParameterTypes(), invoked.getParameterTypes())) {
                    return true;
                }
            }
            for (Class<?> face : cursor.getInterfaces()) {
                if (declaredOn(face, invoked)) {
                    return true;
                }
            }
            cursor = cursor.getSuperclass();
        }
        return false;
    }
}
"""

_SPEC = """\
// @ts-nocheck
jest.mock({module});

import * as answer from {answer_import};
import * as concept from {module};

function recorded(value, seen) {{
    if (value === null || value === undefined) return false;
    if (typeof value !== "object" && typeof value !== "function") return false;
    if (seen.has(value)) return false;
    seen.add(value);
    if (typeof value === "function" && value.mock && value.mock.calls && value.mock.calls.length > 0) {{
        return true;
    }}
    if (typeof value === "function" && value.mock && value.mock.instances) {{
        for (const inst of value.mock.instances) {{
            if (recorded(inst, seen)) return true;
        }}
    }}
    const names = Object.getOwnPropertyNames(value);
    for (const key of names) {{
        if (key === "caller" || key === "callee" || key === "arguments" || key === "prototype") continue;
        try {{
            if (recorded(value[key], seen)) return true;
        }} catch (err) {{
            continue;
        }}
    }}
    if (typeof value === "function" && value.prototype) {{
        for (const key of Object.getOwnPropertyNames(value.prototype)) {{
            if (key === "constructor") continue;
            try {{
                if (recorded(value.prototype[key], seen)) return true;
            }} catch (err) {{
                continue;
            }}
        }}
    }}
    return false;
}}

describe("concept mock recorded a call", () => {{
    it("fails unless the concept mock was called", () => {{
        const samples = [undefined, {{}}, [], "", 0, null, jest.fn()];
        for (const name of Object.keys(answer)) {{
            const fn = answer[name];
            if (typeof fn !== "function") continue;
            for (let count = 0; count <= 4; count++) {{
                try {{
                    fn(...samples.slice(0, count));
                }} catch (err) {{
                    continue;
                }}
            }}
        }}
        const target = concept[{label}];
        if (!recorded(target, new Set())) {{
            throw new Error("concept mock was not called");
        }}
    }});
}});
"""

CLIENT = """public class Client {
    public static int uses;

    public Client() {
        uses++;
    }

    public int run() {
        uses++;
        return 7;
    }
}
"""

CHECK = """public class Check {
    public static void main(String[] args) {
        Client given = new Client();
        int before = Client.uses;
        new Answer().answer(given);
        if (Client.uses == before) {
            System.exit(2);
        }
    }
}
"""


@dataclass(frozen=True)
class _Concept:
    domain: str
    repo: Path
    module: str
    label: str
    source_file: str
    kind: str
    fqcn: str


@dataclass
class _Group:
    proc: subprocess.Popen[str] | None = None
    pgid: int | None = None


def local_client_exit(answer: str | None, *, timeout: float = 30) -> int:
    """Compile the local checker and run it. The process exit code is the result."""
    root = Path(tempfile.mkdtemp(prefix="slm-client-"))
    try:
        (root / "Client.java").write_text(CLIENT, encoding="utf-8")
        (root / "Check.java").write_text(CHECK, encoding="utf-8")
        sources = ["Client.java", "Check.java"]
        if answer is not None:
            (root / "Answer.java").write_text(answer, encoding="utf-8")
            sources.append("Answer.java")
        compiled = run_project_command(["javac", *sources], cwd=root, timeout=timeout)
        if compiled.exit_code != 0:
            return compiled.exit_code
        return run_project_command(["java", "Check"], cwd=root, timeout=timeout).exit_code
    finally:
        shutil.rmtree(root)


def project_check(concept_row: dict, rel_path: str) -> dict | None:
    """A project_test command, or None when this concept is not covered."""
    found = _resolve(concept_row if isinstance(concept_row, dict) else {})
    name = Path(str(rel_path or "")).name
    if found is None or not name or name in {".", ".."}:
        return None
    return {
        "type": "project_test",
        "path": name,
        "argv": [
            sys.executable,
            "-m",
            "slm_test_gen.upstream_behavior",
            "run",
            "--domain",
            found.domain,
            "--module",
            found.module,
            "--label",
            found.label,
            "--source-file",
            found.source_file,
            "--answer",
            "{work}/" + name,
        ],
        "timeout_seconds": TIMEOUT_SECONDS,
    }


def run_upstream(
    domain: str,
    module: str,
    label: str,
    source_file: str,
    answer: Path,
    *,
    timeout: float = TIMEOUT_SECONDS,
    log_path: Path | None = None,
) -> int:
    """Run the generic harness for one concept. The process exit code is the result."""
    found = _resolve({"label": label, "source_file": source_file, "domain": domain})
    if found is None or found.domain != domain or found.module != module or found.label != label:
        return 2
    answer = Path(answer)
    if not answer.is_file():
        return 2
    log_path = log_path or (_TMP / f"slm-upstream-{uuid.uuid4().hex}.log")
    if found.domain == "drivine":
        return _drivine_exit(found, answer, timeout=timeout, log_path=log_path)
    return _jvm_exit(found, answer, timeout=timeout, log_path=log_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="slm_test_gen.upstream_behavior")
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--domain", required=True)
    run_parser.add_argument("--module", required=True)
    run_parser.add_argument("--label", required=True)
    run_parser.add_argument("--source-file", required=True)
    run_parser.add_argument("--answer", required=True, type=Path)
    run_parser.add_argument("--timeout", type=float, default=TIMEOUT_SECONDS)
    run_parser.add_argument("--log", type=Path)
    args = parser.parse_args(argv)
    if args.command != "run":
        return 2
    return run_upstream(
        args.domain,
        args.module,
        args.label,
        args.source_file,
        args.answer,
        timeout=args.timeout,
        log_path=args.log,
    )


def _resolve(concept_row: dict) -> _Concept | None:
    label = str(concept_row.get("label") or "").strip()
    source_file = str(concept_row.get("source_file") or "").replace("\\", "/").lstrip("/")
    if not label or not source_file or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", label):
        return None
    located = _locate(str(concept_row.get("source") or ""), source_file, str(concept_row.get("domain") or ""))
    if located is None:
        return None
    domain, repo, path = located
    text = path.read_text(encoding="utf-8", errors="replace")
    kind = _kind(text, path.suffix.lower(), label)
    if kind is None:
        return None
    if domain == "drivine":
        module = _ts_module(repo, path)
        if not module:
            return None
        return _Concept(domain, repo, module, label, path.relative_to(repo).as_posix(), kind, "")
    module = _maven_module(repo, path)
    if not module:
        return None
    package = _package_name(text)
    fqcn = f"{package}.{label}" if package else label
    return _Concept(domain, repo, module, label, path.relative_to(repo).as_posix(), kind, fqcn)


def _locate(source: str, source_file: str, domain: str) -> tuple[str, Path, Path] | None:
    ordered: list[tuple[str, Path]] = []
    drivine_named = source in {"drivine", "liberation-data"} or domain == "drivine"
    if drivine_named and _is_dir(DRIVINE_ROOT):
        ordered.append(("drivine", DRIVINE_ROOT))
    if domain in {"", "embabel"}:
        named = EMBABEL_CHECKOUTS / source if source else None
        if named is not None and _is_dir(named):
            ordered.append(("embabel", named))
        for child in _children(EMBABEL_CHECKOUTS):
            if named is None or child != named:
                ordered.append(("embabel", child))
    if not drivine_named and domain in {"", "drivine"} and _is_dir(DRIVINE_ROOT):
        ordered.append(("drivine", DRIVINE_ROOT))
    for found_domain, repo in ordered:
        candidate = repo / source_file
        if candidate.is_file():
            return found_domain, repo, candidate
        if source:
            nested = repo / source / source_file
            if nested.is_file():
                return found_domain, repo, nested
    return None


def _kind(text: str, suffix: str, label: str) -> str | None:
    if suffix not in {".java", ".kt", ".kts", ".ts", ".tsx", ".js"}:
        return None
    masked = _mask(text)
    found: list[str] = []
    for match in _DECL_RE.finditer(masked):
        if match.group("name") != label or _depth_at(masked, match.start()) != 0:
            continue
        words = set(match.group("prefix").split())
        words.add(match.group("kw"))
        found.append(_classify(words, match.group("kw"), suffix))
    kinds = {item for item in found if item}
    if len(kinds) != 1:
        return None
    return kinds.pop()


def _classify(words: set[str], keyword: str, suffix: str) -> str:
    jvm = suffix in {".java", ".kt", ".kts"}
    script = suffix in {".ts", ".tsx", ".js"}
    if "enum" in words or keyword == "enum":
        return ""
    if keyword in {"interface", "annotation", "object", "record", "type"} or "annotation" in words:
        return ""
    if keyword in {"fun", "function"}:
        if script and "export" in words:
            return "ts_function"
        return ""
    if keyword != "class":
        return ""
    if words & {"abstract", "sealed", "inner", "value", "enum", "annotation"}:
        return ""
    if jvm:
        return "jvm_class"
    if script and "export" in words:
        return "ts_class"
    return ""


def _maven_module(repo: Path, source: Path) -> str | None:
    current = source.parent
    while True:
        if (current / "pom.xml").is_file():
            if current == repo:
                return "."
            try:
                return current.relative_to(repo).as_posix()
            except ValueError:
                return None
        if current == repo:
            return None
        parent = current.parent
        if parent == current:
            return None
        current = parent


def _ts_module(repo: Path, source: Path) -> str | None:
    config_path = repo / "tsconfig.json"
    if not config_path.is_file():
        return None
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    options = config.get("compilerOptions") if isinstance(config, dict) else None
    if not isinstance(options, dict):
        return None
    base = (repo / str(options.get("baseUrl") or ".")).resolve()
    try:
        relative = source.resolve().relative_to(base).as_posix()
    except ValueError:
        return None
    stem = re.sub(r"\.(d\.ts|tsx|ts|jsx|js|mjs|cjs)$", "", relative)
    paths = options.get("paths") if isinstance(options.get("paths"), dict) else {}
    best: tuple[int, str] | None = None
    for alias, targets in paths.items():
        if not isinstance(alias, str) or "*" not in alias or not isinstance(targets, list) or not targets:
            continue
        target = str(targets[0])
        if "*" not in target:
            continue
        alias_prefix, alias_suffix = alias.split("*", 1)
        target_prefix, target_suffix = target.split("*", 1)
        if not stem.startswith(target_prefix) or not stem.endswith(target_suffix):
            continue
        middle = stem[len(target_prefix) : len(stem) - len(target_suffix) if target_suffix else len(stem)]
        if "/" in middle and target_prefix == "":
            continue
        score = len(target_prefix)
        if best is None or score > best[0]:
            best = (score, f"{alias_prefix}{middle}{alias_suffix}")
    return best[1] if best else None


def _package_name(text: str) -> str:
    masked = _mask(text)
    match = re.search(r"(?m)^\s*package\s+([A-Za-z_][A-Za-z0-9_.]*)", masked)
    return match.group(1) if match else ""


def _jvm_exit(concept: _Concept, answer: Path, *, timeout: float, log_path: Path) -> int:
    group = _Group()
    run_dir = Path(tempfile.mkdtemp(prefix="slm-jvm-", dir=_TMP))
    try:
        classpath, status = _classpath(concept, group, timeout, log_path)
        if classpath is None:
            return status
        language = _answer_language(answer, "embabel")
        harness = "SlmH" + uuid.uuid4().hex
        classes = run_dir / "classes"
        classes.mkdir()
        source_dir = run_dir / "src"
        source_dir.mkdir()
        answer_copy = source_dir / answer.name
        shutil.copyfile(answer, answer_copy)
        (source_dir / f"{harness}.java").write_text(_HARNESS.replace("CLASSNAME", harness), encoding="utf-8")
        if language == "kotlin":
            compiled = _kotlin_compile(answer_copy, classes, classpath, timeout, log_path, group)
            if compiled != 0:
                return compiled
            compiled = _javac([source_dir / f"{harness}.java"], classes, classpath, timeout, log_path, group)
        else:
            compiled = _javac(
                [answer_copy, source_dir / f"{harness}.java"],
                classes,
                classpath,
                timeout,
                log_path,
                group,
            )
        if compiled != 0:
            return compiled
        extension = classes / "META-INF" / "mockito-extensions"
        extension.mkdir(parents=True)
        (extension / "org.mockito.plugins.MockMaker").write_text("mock-maker-inline\n", encoding="utf-8")
        names = _class_names(classes, harness)
        if not names:
            return 1
        runtime = os.pathsep.join([str(classes), classpath])
        return _run(
            ["java", "-cp", runtime, harness, concept.fqcn, *names],
            cwd=run_dir,
            timeout=min(timeout, 120),
            log_path=log_path,
            group=group,
        )
    finally:
        _stop(group)
        shutil.rmtree(run_dir, ignore_errors=True)


def _classpath(concept: _Concept, group: _Group, timeout: float, log_path: Path) -> tuple[str | None, int]:
    pom = concept.repo / "pom.xml" if concept.module == "." else concept.repo / concept.module / "pom.xml"
    classes = (
        concept.repo / "target" / "classes"
        if concept.module == "."
        else concept.repo / concept.module / "target" / "classes"
    )
    if not pom.is_file():
        return None, 2
    digest = hashlib.sha256(pom.read_bytes()).hexdigest()[:16]
    cache = _CP_CACHE / f"{digest}-{concept.module.replace('/', '-')}.classpath"
    if cache.is_file():
        cached = cache.read_text(encoding="utf-8").strip()
        return _with_classes(cached, classes), 0
    worktree = _add_worktree(concept.repo)
    if worktree is None:
        return None, 1
    output = _TMP / f"slm-cp-{uuid.uuid4().hex}.txt"
    argv = ["mvn", "-q", "-f", str(worktree / "pom.xml")]
    if concept.module != ".":
        argv.extend(["-pl", concept.module])
    argv.extend(
        [
            "-DincludeScope=test",
            "dependency:build-classpath",
            f"-Dmdep.outputFile={output}",
        ]
    )
    try:
        code = _run(argv, cwd=worktree, timeout=min(timeout, 300), log_path=log_path, group=group)
        if code != 0 or not output.is_file():
            return None, code or 1
        text = output.read_text(encoding="utf-8", errors="replace").strip()
        text = _remap_classpath(text, worktree, concept.repo)
        _CP_CACHE.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_name(cache.name + f".{uuid.uuid4().hex}.tmp")
        temporary.write_text(text + "\n", encoding="utf-8")
        os.replace(temporary, cache)
        return _with_classes(text, classes), 0
    finally:
        _stop(group)
        _unlink_exact(output)
        _remove_worktree(concept.repo, worktree)


def _drivine_exit(concept: _Concept, answer: Path, *, timeout: float, log_path: Path) -> int:
    group = _Group()
    worktree = _add_worktree(concept.repo)
    if worktree is None:
        return 1
    created: list[Path] = []
    try:
        modules = concept.repo / "node_modules"
        link = worktree / "node_modules"
        if modules.is_dir() and not link.exists():
            link.symlink_to(modules)
            created.append(link)
        run_id = uuid.uuid4().hex
        folder = worktree / "test" / f"slm-{run_id}"
        folder.mkdir(parents=True)
        created.append(folder)
        stem = f"slm-answer-{run_id}"
        suffix = answer.suffix if answer.suffix else ".ts"
        answer_path = folder / f"{stem}{suffix}"
        shutil.copyfile(answer, answer_path)
        created.append(answer_path)
        spec_path = folder / f"slm-call-{run_id}.spec.ts"
        spec_path.write_text(
            _SPEC.format(
                module=json.dumps(concept.module),
                answer_import=json.dumps("./" + stem),
                label=json.dumps(concept.label),
            ),
            encoding="utf-8",
        )
        created.append(spec_path)
        spec_rel = spec_path.relative_to(worktree).as_posix()
        cache_dir = _TMP / f"slm-jest-{run_id}"
        env = os.environ.copy()
        env["DRIVINE_TEST_CONTAINERS_STARTED"] = "true"
        env["CI"] = "true"
        return _run(
            [
                "npm",
                "test",
                "--",
                spec_rel,
                f"--cacheDirectory={cache_dir}",
                "--runInBand",
                "--coverage=false",
                "--watchAll=false",
            ],
            cwd=worktree,
            timeout=min(timeout, 180),
            log_path=log_path,
            group=group,
            env=env,
        )
    finally:
        _stop(group)
        for path in reversed(created):
            _unlink_tree(path)
        if worktree is not None:
            _remove_worktree(concept.repo, worktree)


def _javac(sources: list[Path], classes: Path, classpath: str, timeout: float, log_path: Path, group: _Group) -> int:
    return _run(
        ["javac", "-encoding", "UTF-8", "-cp", classpath, "-d", str(classes), *[str(path) for path in sources]],
        cwd=classes.parent,
        timeout=min(timeout, 120),
        log_path=log_path,
        group=group,
    )


def _kotlin_compile(source: Path, classes: Path, classpath: str, timeout: float, log_path: Path, group: _Group) -> int:
    jars = _kotlinc_jars()
    if not jars:
        _append(log_path, "\nkotlin compiler jars are not in the local Maven repository\n")
        return 127
    return _run(
        [
            "java",
            "--enable-native-access=ALL-UNNAMED",
            "-cp",
            os.pathsep.join(jars),
            "org.jetbrains.kotlin.cli.jvm.K2JVMCompiler",
            "-no-stdlib",
            "-no-reflect",
            "-classpath",
            classpath,
            "-d",
            str(classes),
            str(source),
        ],
        cwd=classes.parent,
        timeout=min(timeout, 180),
        log_path=log_path,
        group=group,
    )


def _kotlinc_jars() -> list[str]:
    root = Path.home() / ".m2" / "repository"
    jars = [root / relative for relative in _KOTLINC_JARS]
    if any(not path.is_file() for path in jars):
        return []
    return [str(path) for path in jars]


def _class_names(classes: Path, harness: str) -> list[str]:
    names = []
    for path in sorted(classes.rglob("*.class")):
        relative = path.relative_to(classes).as_posix()
        if "$" in relative or relative.endswith("package-info.class") or relative.endswith("module-info.class"):
            continue
        name = relative[: -len(".class")].replace("/", ".")
        if name == harness or name.startswith("META-INF"):
            continue
        names.append(name)
    return names


def _answer_language(answer: Path, domain: str) -> str:
    suffix = answer.suffix.lower()
    if suffix in {".kt", ".kts"}:
        return "kotlin"
    if suffix == ".java":
        return "java"
    if domain == "drivine" or suffix in {".ts", ".tsx", ".js"}:
        return "ts"
    text = answer.read_text(encoding="utf-8", errors="replace")
    if re.search(r"(?m)^\s*(fun |data class |val |var )", text):
        return "kotlin"
    return "java"


def _with_classes(classpath: str, classes: Path) -> str:
    parts = [part for part in classpath.split(os.pathsep) if part]
    if classes.is_dir() and str(classes) not in parts:
        parts.append(str(classes))
    return os.pathsep.join(parts)


def _remap_classpath(classpath: str, worktree: Path, repo: Path) -> str:
    parts = []
    for part in classpath.split(os.pathsep):
        if not part:
            continue
        path = Path(part)
        try:
            relative = path.resolve().relative_to(worktree.resolve())
        except (ValueError, OSError):
            parts.append(part)
            continue
        mapped = repo / relative
        parts.append(str(mapped if mapped.exists() else path))
    return os.pathsep.join(parts)


def _add_worktree(repo: Path) -> Path | None:
    path = _TMP / f"slm-wt-{uuid.uuid4().hex}"
    if not _under_tmp(path):
        return None
    completed = subprocess.run(
        ["git", "-C", str(repo), "worktree", "add", "--detach", str(path), "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0 or not path.is_dir():
        _remove_worktree(repo, path)
        return None
    return path


def _remove_worktree(repo: Path, worktree: Path) -> None:
    if not _under_tmp(worktree):
        return
    link = worktree / "node_modules"
    if link.is_symlink():
        link.unlink()
    subprocess.run(
        ["git", "-C", str(repo), "worktree", "remove", "--force", str(worktree)],
        capture_output=True,
        text=True,
        check=False,
    )
    subprocess.run(
        ["git", "-C", str(repo), "worktree", "prune"],
        capture_output=True,
        text=True,
        check=False,
    )
    if worktree.exists() and _under_tmp(worktree):
        link = worktree / "node_modules"
        if link.is_symlink():
            link.unlink()
        shutil.rmtree(worktree, ignore_errors=True)


def _run(
    argv: list[str],
    *,
    cwd: Path,
    timeout: float,
    log_path: Path,
    group: _Group | None = None,
    env: dict[str, str] | None = None,
) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    group = group or _Group()
    with log_path.open("a", encoding="utf-8", errors="replace") as log:
        log.write("$ " + " ".join(argv) + "\n")
        try:
            proc = subprocess.Popen(
                argv,
                cwd=cwd,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
                env=env,
            )
        except FileNotFoundError as exc:
            log.write(f"\ncommand not runnable: {exc.filename}\n")
            return 127
        group.proc = proc
        group.pgid = proc.pid
        try:
            return proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            log.write("\ncommand timed out\n")
            _stop(group)
            return 124


def _stop(group: _Group) -> None:
    proc = group.proc
    pgid = group.pgid
    if pgid is not None and proc is not None and proc.poll() is None:
        _kill_group(pgid)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
                proc.wait(timeout=5)
            except (subprocess.TimeoutExpired, ProcessLookupError, PermissionError, OSError):
                return
    group.proc = None
    group.pgid = None


def _kill_group(pgid: int) -> None:
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        return


def _unlink_exact(path: Path) -> None:
    try:
        if path.is_symlink() or path.is_file():
            path.unlink()
    except OSError:
        return


def _unlink_tree(path: Path) -> None:
    if path.is_symlink():
        path.unlink()
        return
    if path.is_file():
        path.unlink()
        return
    if path.is_dir() and _under_tmp(path):
        shutil.rmtree(path, ignore_errors=True)


def _under_tmp(path: Path) -> bool:
    try:
        return path.resolve().is_relative_to(_TMP.resolve())
    except OSError:
        return False


def _append(log_path: Path, text: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", errors="replace") as log:
        log.write(text)


def _children(root: Path) -> list[Path]:
    if not _is_dir(root):
        return []
    try:
        return sorted(path for path in root.iterdir() if path.is_dir() and not path.name.startswith("."))
    except OSError:
        return []


def _is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def _mask(text: str) -> str:
    out: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        if text.startswith("/*", index):
            end = text.find("*/", index + 2)
            end = length if end < 0 else end + 2
            out.append(" " * (end - index))
            index = end
            continue
        if text.startswith("//", index):
            end = text.find("\n", index)
            end = length if end < 0 else end
            out.append(" " * (end - index))
            index = end
            continue
        if text.startswith('"""', index):
            end = text.find('"""', index + 3)
            end = length if end < 0 else end + 3
            out.append(" " * (end - index))
            index = end
            continue
        if text[index] in {'"', "'", "`"}:
            end = _skip_string(text, index)
            out.append(" " * (end - index))
            index = end
            continue
        out.append(text[index])
        index += 1
    return "".join(out)


def _skip_string(text: str, start: int) -> int:
    quote = text[start]
    index = start + 1
    while index < len(text):
        if text[index] == "\\":
            index += 2
            continue
        if text[index] == quote:
            return index + 1
        if quote != "`" and text[index] == "\n":
            return index
        index += 1
    return len(text)


def _depth_at(text: str, index: int) -> int:
    depth = 0
    for char in text[:index]:
        if char == "{":
            depth += 1
        elif char == "}":
            depth = max(0, depth - 1)
    return depth


if __name__ == "__main__":
    sys.exit(main())
