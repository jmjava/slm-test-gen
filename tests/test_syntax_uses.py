"""A call counts only when it uses the concept.

Java, Kotlin, and TypeScript grammars are installed in the venv. Each case
runs once per language. A snippet that does not parse fails the test instead
of looking like a rejection.
"""

from __future__ import annotations

import unittest

from slm_test_gen.syntax import _parser, answer_uses, caller_span, caller_span_with_imports

LOCAL = {
    ".java": """
class U {
    void go() {
        Client c = make();
        c.run();
    }
}
""",
    ".kt": """
fun go() {
    val c: Client = make()
    c.run()
}
""",
    ".ts": """
function go() {
    const c: Client = make();
    c.run();
}
""",
}

PARAMETER = {
    ".java": """
class U {
    void go(Client c) {
        c.run();
    }
}
""",
    ".kt": """
fun go(c: Client) {
    c.run()
}
""",
    ".ts": """
function go(c: Client) {
    c.run();
}
""",
}

OPTIONAL_PARAMETER = {
    ".ts": """
function go(c?: Client) {
    c.run();
}
""",
}

FIELD = {
    ".java": """
class U {
    Client client;
    void go() {
        this.client.run();
    }
}
""",
    ".kt": """
class U {
    val client: Client = make()
    fun go() {
        this.client.run()
    }
}
""",
    ".ts": """
class U {
    client: Client;
    go() {
        this.client.run();
    }
}
""",
}

CONSTRUCTOR = {
    ".java": """
class U {
    void go() {
        new Client();
    }
}
""",
    ".kt": """
fun go() {
    Client()
}
""",
    ".ts": """
function go() {
    new Client();
}
""",
}

STATIC = {
    ".java": """
class U {
    void go() {
        Client.foo();
    }
}
""",
    ".kt": """
fun go() {
    Client.foo()
}
""",
    ".ts": """
function go() {
    Client.foo();
}
""",
}

OUTER_GENERIC = {
    ".java": """
class U {
    void go() {
        Client<String> c = make();
        c.run();
    }
}
""",
    ".kt": """
fun go() {
    val c: Client<String> = make()
    c.run()
}
""",
    ".ts": """
function go() {
    const c: Client<string> = make();
    c.run();
}
""",
}

CONTAINER = {
    ".java": """
class U {
    void go() {
        List<Client> xs = List.of();
        xs.get(0);
    }
}
""",
    ".kt": """
fun go() {
    val xs: List<Client> = listOf()
    xs.get(0)
}
""",
    ".ts": """
function go() {
    const xs: List<Client> = List.of();
    xs.get(0);
}
""",
}

CONTAINER_CONSTRUCTOR = {
    ".java": """
class U {
    void go() {
        new ArrayList<Client>();
    }
}
""",
    ".kt": """
fun go() {
    ArrayList<Client>()
}
""",
    ".ts": """
function go() {
    new List<Client>();
}
""",
}

TO_STRING = {
    ".java": """
class U {
    void go(Client c) {
        c.toString();
    }
}
""",
    ".kt": """
fun go(c: Client) {
    c.toString()
}
""",
    ".ts": """
function go(c: Client) {
    c.toString();
}
""",
}

HASH_CODE = {
    ".java": """
class U {
    void go(Client c) {
        c.hashCode();
    }
}
""",
    ".kt": """
fun go(c: Client) {
    c.hashCode()
}
""",
    ".ts": """
function go(c: Client) {
    c.hashCode();
}
""",
}

EQUALS = {
    ".java": """
class U {
    void go(Client c) {
        c.equals(x);
    }
}
""",
    ".kt": """
fun go(c: Client) {
    c.equals(x)
}
""",
    ".ts": """
function go(c: Client) {
    c.equals(x);
}
""",
}

GET_CLASS = {
    ".java": """
class U {
    void go(Client c) {
        c.getClass();
    }
}
""",
    ".kt": """
fun go(c: Client) {
    c.getClass()
}
""",
    ".ts": """
function go(c: Client) {
    c.getClass();
}
""",
}

OTHER_OBJECT = {
    ".java": """
class U {
    void go(Client c) {
        c.NAME();
    }
}
""",
    ".kt": """
fun go(c: Client) {
    c.NAME()
}
""",
    ".ts": """
function go(c: Client) {
    c.NAME();
}
""",
}

CLASS_LITERAL = {
    ".java": """
class U {
    void go() {
        System.out.println(Client.class);
    }
}
""",
    ".kt": """
fun go() {
    println(Client::class)
}
""",
    # TypeScript has no class-literal production. A bare mention is not a call.
    ".ts": """
function go() {
    console.log(Client);
}
""",
}

CAST = {
    ".java": """
class U {
    void go() {
        List.of((Client) null);
    }
}
""",
    ".kt": """
fun go() {
    listOf(null as Client)
}
""",
    ".ts": """
function go() {
    console.log(null as Client);
}
""",
}

ANGLE_CAST = {
    ".ts": """
function go() {
    console.log(<Client>null);
}
""",
}

CALLER_SPAN = {
    ".java": """
class Bag {
    void a(Client c) {}
    void b(Client c, int times, String note) {
        c.run();
    }
}
""",
    ".kt": """
fun a(c: Client) {
}
fun b(c: Client, times: Int, note: String) {
    c.run()
}
""",
    ".ts": """
function a(c: Client) {
}
function b(c: Client, times: number, note: string) {
    c.run();
}
""",
}

IDLE_ONLY = {
    ".java": """
class Bag {
    void a(Client c) {}
}
""",
    ".kt": """
fun a(c: Client) {
}
""",
    ".ts": """
function a(c: Client) {
}
""",
}


class SyntaxUsesTests(unittest.TestCase):
    def test_local_variable_call(self) -> None:
        self._each(LOCAL, True)

    def test_parameter_call(self) -> None:
        self._each(PARAMETER, True)

    def test_typescript_optional_parameter_call(self) -> None:
        self._each(OPTIONAL_PARAMETER, True)

    def test_field_receiver_call(self) -> None:
        self._each(FIELD, True)

    def test_constructor_call(self) -> None:
        self._each(CONSTRUCTOR, True)

    def test_static_call(self) -> None:
        self._each(STATIC, True)

    def test_outer_generic_call(self) -> None:
        self._each(OUTER_GENERIC, True)

    def test_container_generic_is_not_a_call(self) -> None:
        self._each(CONTAINER, False)

    def test_container_constructor_is_not_a_call(self) -> None:
        self._each(CONTAINER_CONSTRUCTOR, False)

    def test_to_string_is_not_a_call(self) -> None:
        self._each(TO_STRING, False)

    def test_hash_code_is_not_a_call(self) -> None:
        self._each(HASH_CODE, False)

    def test_equals_is_not_a_call(self) -> None:
        self._each(EQUALS, False)

    def test_get_class_is_not_a_call(self) -> None:
        self._each(GET_CLASS, False)

    def test_other_object_methods_are_not_calls(self) -> None:
        for name in ("notify", "notifyAll", "wait", "clone", "finalize"):
            samples = {suffix: body.replace("NAME", name) for suffix, body in OTHER_OBJECT.items()}
            self._each(samples, False, label=name)

    def test_class_literal_is_not_a_call(self) -> None:
        self._each(CLASS_LITERAL, False)

    def test_cast_is_not_a_call(self) -> None:
        self._each(CAST, False)

    def test_typescript_angle_cast_is_not_a_call(self) -> None:
        self._each(ANGLE_CAST, False)

    def test_caller_span_is_the_declaration_that_calls(self) -> None:
        for suffix, source in CALLER_SPAN.items():
            with self.subTest(suffix=suffix):
                self._parses(source, suffix)
                span = caller_span(source, suffix, "Client")
                self.assertIsNotNone(span)
                assert span is not None
                self.assertTrue(answer_uses(span, suffix, "Client"))
                self.assertNotIn("fun a" if suffix == ".kt" else "function a" if suffix == ".ts" else "void a", span)

    def test_idle_declaration_has_no_caller_span(self) -> None:
        for suffix, source in IDLE_ONLY.items():
            with self.subTest(suffix=suffix):
                self._parses(source, suffix)
                self.assertIsNone(caller_span(source, suffix, "Client"))

    def test_java_caller_keeps_the_import_it_uses(self) -> None:
        source = """\
/*
 * Copyright 2024 Example.
 */
import java.util.List;
import com.acme.Unused;

class Bag {
    void run() {
        List<Client> items = names();
        Client client = new Client();
        client.run();
    }
}
"""
        self._parses(source, ".java")
        span = caller_span(source, ".java", "Client")
        self.assertIsNotNone(span)
        assert span is not None
        self.assertNotIn("import", span)
        self.assertNotIn("Copyright", span)
        self.assertIn("client.run()", span)
        combined = caller_span_with_imports(source, ".java", "Client")
        self.assertIsNotNone(combined)
        assert combined is not None
        self.assertTrue(combined.startswith("import java.util.List;"))
        self.assertIn(span, combined)
        self.assertNotIn("Unused", combined)
        self.assertNotIn("Copyright", combined)
        self.assertTrue(answer_uses(combined, ".java", "Client"))

    def test_caller_span_without_imports_is_the_declaration(self) -> None:
        source = """\
class Bag {
    void b(Client c) {
        c.run();
    }
}
"""
        self._parses(source, ".java")
        span = caller_span(source, ".java", "Client")
        self.assertIsNotNone(span)
        assert span is not None
        self.assertNotIn("import", span)
        self.assertIn("void b", span)
        self.assertEqual(caller_span_with_imports(source, ".java", "Client"), span)

    def test_star_import_is_kept_when_its_names_cannot_be_checked(self) -> None:
        source = """\
import java.util.*;
import com.acme.Unused;

class Bag {
    void run(Client c) {
        c.run();
    }
}
"""
        combined = caller_span_with_imports(source, ".java", "Client")
        self.assertIsNotNone(combined)
        assert combined is not None
        self.assertIn("import java.util.*;", combined)
        self.assertNotIn("Unused", combined)

    def test_python_and_typescript_keep_an_import_whose_name_appears(self) -> None:
        python = """\
import os
from pathlib import Path
from unused.mod import Missing

def run():
    item = Path("x")
    client = Client()
    return client.run()
"""
        typescript = """\
import { List } from "java.util";
import { Missing } from "other";

function run() {
    const items: List<Client> = make();
    const client = new Client();
    client.run();
}
"""
        self._parses(python, ".py")
        self._parses(typescript, ".ts")
        py = caller_span_with_imports(python, ".py", "Client")
        ts = caller_span_with_imports(typescript, ".ts", "Client")
        self.assertIsNotNone(py)
        self.assertIsNotNone(ts)
        assert py is not None and ts is not None
        self.assertIn("from pathlib import Path", py)
        self.assertNotIn("Missing", py)
        self.assertNotIn("import os", py)
        self.assertIn('import { List } from "java.util";', ts)
        self.assertNotIn("Missing", ts)

    def _each(self, samples: dict[str, str], expected: bool, label: str = "") -> None:
        for suffix, source in samples.items():
            with self.subTest(suffix=suffix, label=label):
                self._parses(source, suffix)
                self.assertEqual(answer_uses(source, suffix, "Client"), expected)

    def _parses(self, source: str, suffix: str) -> None:
        parser = _parser(suffix)
        self.assertIsNotNone(parser, suffix)
        assert parser is not None
        tree = parser.parse(source.encode("utf-8"))
        self.assertFalse(tree.root_node.has_error, msg=f"{suffix} did not parse:\n{source}")
