"""A caller is kept only when the source imports the concept and calls it."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.parse_confirm import confirm_usage

JAVA = "import com.example.Client; client.run()"
PYTHON = "from drivine import Session; Session()"


class ParseConfirmTest(unittest.TestCase):
    def test_java_import_and_call_confirms_client(self) -> None:
        self.assertEqual(confirm_usage(JAVA, "Client"), "Client")

    def test_java_import_without_call_raises(self) -> None:
        with self.assertRaises(ValueError):
            confirm_usage("import com.example.Client;", "Client")

    def test_java_call_without_import_raises(self) -> None:
        with self.assertRaises(ValueError):
            confirm_usage("client.run()", "Client")

    def test_python_import_and_call_confirms_session(self) -> None:
        self.assertEqual(confirm_usage(PYTHON, "Session"), "Session")
        self.assertEqual(confirm_usage("from drivine import Session Session()", "Session"), "Session")

    def test_python_import_without_call_raises(self) -> None:
        with self.assertRaises(ValueError):
            confirm_usage("from drivine import Session", "Session")

    def test_python_call_without_import_raises(self) -> None:
        with self.assertRaises(ValueError):
            confirm_usage("Session()", "Session")

    def test_comment_only_mention_is_not_a_call(self) -> None:
        comments = (
            "import com.example.Client; // client.run()",
            "import com.example.Client; /* client.run() */",
            "// import com.example.Client; client.run()",
            "client.run(); // import com.example.Client;",
            "from drivine import Session # Session()",
            "from drivine import Session; # Session()",
            "Session() # from drivine import Session",
        )
        for source in comments:
            with self.assertRaises(ValueError):
                concept = "Session" if "Session" in source else "Client"
                confirm_usage(source, concept)

    def test_call_beside_a_comment_still_confirms(self) -> None:
        self.assertEqual(confirm_usage("import com.example.Client; client.run(); // note", "Client"), "Client")
        self.assertEqual(confirm_usage("from drivine import Session; Session() # note", "Session"), "Session")

    def test_string_only_mention_is_not_a_call(self) -> None:
        with self.assertRaises(ValueError):
            confirm_usage('import com.example.Client; "client.run()"', "Client")
        with self.assertRaises(ValueError):
            confirm_usage('from drivine import Session; "Session()"', "Session")

    def test_non_string_raises_before_scan(self) -> None:
        bad_sources = (
            None,
            1,
            1.5,
            True,
            False,
            b"import com.example.Client; client.run()",
            ["import com.example.Client; client.run()"],
        )
        for source in bad_sources:
            with self.assertRaises(ValueError):
                confirm_usage(source, "Client")
        bad_concepts = (None, 1, 1.5, True, False, b"Client", ["Client"])
        for concept in bad_concepts:
            with self.assertRaises(ValueError):
                confirm_usage(JAVA, concept)
        with self.assertRaises(ValueError):
            confirm_usage(None, None)

    def test_newline_carriage_return_or_nul_raises_before_scan(self) -> None:
        for mark in ("\n", "\r", "\0"):
            with self.assertRaises(ValueError):
                confirm_usage(JAVA + mark, "Client")
            with self.assertRaises(ValueError):
                confirm_usage("import com.example.Client;" + mark + "client.run()", "Client")
            with self.assertRaises(ValueError):
                confirm_usage(JAVA, "Client" + mark)
            with self.assertRaises(ValueError):
                confirm_usage(PYTHON + mark, "Session")
            with self.assertRaises(ValueError):
                confirm_usage(PYTHON, "Session" + mark)

    def test_blank_concept_raises(self) -> None:
        for concept in ("", " ", "\t", " \t "):
            with self.assertRaises(ValueError):
                confirm_usage(JAVA, concept)
            with self.assertRaises(ValueError):
                confirm_usage(PYTHON, concept)

    def test_longer_name_does_not_confirm(self) -> None:
        rejected = (
            ("import com.example.ClientExtra; client.run()", "Client"),
            ("import com.example.Client; clientExtra.run()", "Client"),
            ("import com.example.Client; notclient.run()", "Client"),
            ("from drivine import SessionManager; Session()", "Session"),
            ("from drivine import Session; MySession()", "Session"),
            ("from drivine import Session; Session", "Session"),
            ("import com.example.Client; client.run", "Client"),
        )
        for source, concept in rejected:
            with self.assertRaises(ValueError):
                confirm_usage(source, concept)

    def test_neither_import_nor_call_raises(self) -> None:
        with self.assertRaises(ValueError):
            confirm_usage("hello", "Client")


if __name__ == "__main__":
    unittest.main()
