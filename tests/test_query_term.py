"""Import-qualified search terms are required before a search string is built."""

from __future__ import annotations

import unittest

from slm_test_gen.query_term import require_term

JAVA_IMPORT = "import com.embabel.agent"
PYTHON_FROM = "from drivine"
PYTHON_IMPORT = "import drivine"


class QueryTermTest(unittest.TestCase):
    def test_java_or_kotlin_import_is_returned_unchanged(self) -> None:
        self.assertIs(require_term(JAVA_IMPORT), JAVA_IMPORT)

    def test_python_imports_are_returned_unchanged(self) -> None:
        self.assertIs(require_term(PYTHON_FROM), PYTHON_FROM)
        self.assertIs(require_term(PYTHON_IMPORT), PYTHON_IMPORT)

    def test_bare_word_raises(self) -> None:
        for term in ("Agent", "drivine", "com.embabel.agent"):
            with self.subTest(term=term):
                with self.assertRaises(ValueError) as caught:
                    require_term(term)
                self.assertEqual(str(caught.exception), "search term must be import-qualified")

    def test_non_string_raises_before_a_search_string_is_built(self) -> None:
        for term in (None, 1, b"import drivine", ["import drivine"], True):
            with self.subTest(term=term):
                with self.assertRaises(ValueError) as caught:
                    require_term(term)
                self.assertEqual(str(caught.exception), "search term must be a string")

    def test_blank_term_raises_before_a_search_string_is_built(self) -> None:
        for term in ("", " ", "   ", "\t"):
            with self.subTest(term=repr(term)):
                with self.assertRaises(ValueError) as caught:
                    require_term(term)
                self.assertEqual(str(caught.exception), "search term is blank")

    def test_newline_raises_before_a_search_string_is_built(self) -> None:
        for term in ("\n", JAVA_IMPORT + "\n", "import com.embabel.agent\nlanguage:Java"):
            with self.subTest(term=repr(term)):
                with self.assertRaises(ValueError) as caught:
                    require_term(term)
                self.assertEqual(
                    str(caught.exception),
                    "search term contains a forbidden character",
                )
                self.assertNotIn(term, str(caught.exception))

    def test_carriage_return_raises_before_a_search_string_is_built(self) -> None:
        for term in ("\r", PYTHON_FROM + "\r", "from drivine\rlanguage:Python"):
            with self.subTest(term=repr(term)):
                with self.assertRaises(ValueError) as caught:
                    require_term(term)
                self.assertEqual(
                    str(caught.exception),
                    "search term contains a forbidden character",
                )
                self.assertNotIn(term, str(caught.exception))

    def test_nul_raises_before_a_search_string_is_built(self) -> None:
        for term in ("\x00", PYTHON_IMPORT + "\x00", "import drivine\x00extra"):
            with self.subTest(term=repr(term)):
                with self.assertRaises(ValueError) as caught:
                    require_term(term)
                self.assertEqual(
                    str(caught.exception),
                    "search term contains a forbidden character",
                )
                self.assertNotIn(term, str(caught.exception))

    def test_double_quote_raises_before_a_search_string_is_built(self) -> None:
        for term in (
            '"',
            JAVA_IMPORT + '"',
            'import com.embabel.agent" OR language:Java',
            '"import com.embabel.agent"',
        ):
            with self.subTest(term=repr(term)):
                with self.assertRaises(ValueError) as caught:
                    require_term(term)
                self.assertEqual(
                    str(caught.exception),
                    "search term contains a forbidden character",
                )
                self.assertNotIn('"', str(caught.exception))
                self.assertNotIn(term, str(caught.exception))

    def test_unqualified_import_line_raises(self) -> None:
        for term in (
            "import",
            "from",
            "import ",
            "from ",
            "import  com.embabel.agent",
            "from drivine import Person",
            " Import com.embabel.agent",
            "Import com.embabel.agent",
            "FROM drivine",
        ):
            with self.subTest(term=repr(term)):
                with self.assertRaises(ValueError) as caught:
                    require_term(term)
                self.assertEqual(str(caught.exception), "search term must be import-qualified")


if __name__ == "__main__":
    unittest.main()
