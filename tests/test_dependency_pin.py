"""Declared dependency versions in pom, Gradle, pyproject, and package.json text."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.dependency_pin import read_dependency_pin

POM = """\
<project xmlns="http://maven.apache.org/POM/4.0.0">
  <dependencies>
    <dependency>
      <groupId>com.other</groupId>
      <artifactId>other</artifactId>
      <version>9.9.9</version>
    </dependency>
    <dependency>
      <groupId>com.acme</groupId>
      <artifactId>mylib</artifactId>
      <version>1.2.3</version>
    </dependency>
  </dependencies>
</project>
"""


class DependencyPinTest(unittest.TestCase):
    def test_each_file_shape_returns_version_unchanged(self) -> None:
        found = (
            read_dependency_pin("pom.xml", POM, "mylib"),
            read_dependency_pin("libs/pom.xml", POM, "mylib"),
            read_dependency_pin(
                "build.gradle",
                'implementation "com.acme:mylib:1.2.3"\n',
                "mylib",
            ),
            read_dependency_pin(
                "build.gradle",
                "implementation 'com.acme:mylib:1.2.3'\n",
                "mylib",
            ),
            read_dependency_pin(
                "app/build.gradle.kts",
                'dependencies { implementation("com.acme:mylib:1.2.3") }\n',
                "mylib",
            ),
            read_dependency_pin(
                "build.gradle",
                "implementation group: 'com.acme', name: 'mylib', version: '1.2.3'\n",
                "mylib",
            ),
            read_dependency_pin(
                "pyproject.toml",
                '[project]\ndependencies = ["mylib==1.2.3"]\n',
                "mylib",
            ),
            read_dependency_pin(
                "pkg/pyproject.toml",
                "[project]\ndependencies = ['mylib==1.2.3']\n",
                "mylib",
            ),
            read_dependency_pin(
                "package.json",
                '{"dependencies":{"embabel":"1.2.3"}}',
                "embabel",
            ),
            read_dependency_pin(
                "app/package.json",
                '{"devDependencies":{"mylib":"1.2.3"}}',
                "mylib",
            ),
        )
        for version in found:
            self.assertEqual(version, "1.2.3")

    def test_non_string_text_raises(self) -> None:
        for text in (None, b"<project/>", 3):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    read_dependency_pin("pom.xml", text, "mylib")

    def test_missing_dependency_names_the_library(self) -> None:
        cases = (
            ("pom.xml", "<project></project>"),
            ("build.gradle", 'implementation "com.acme:other:9.9.9"\n'),
            ("build.gradle.kts", 'implementation("com.acme:other:9.9.9")\n'),
            ("pyproject.toml", 'dependencies = ["other==9.9.9"]\n'),
            (
                "package.json",
                '{"scripts":{"missing-lib":"1.2.3"},"dependencies":{"other":"9.9.9"}}',
            ),
        )
        for filename, text in cases:
            with self.subTest(filename=filename):
                with self.assertRaises(ValueError) as caught:
                    read_dependency_pin(filename, text, "missing-lib")
                self.assertIn("missing-lib", str(caught.exception))

    def test_newline_carriage_return_or_nul_raises(self) -> None:
        samples = (
            (
                "pom.xml",
                "<dependency><artifactId>mylib</artifactId>"
                "<version>1.2.3\n</version></dependency>",
            ),
            (
                "pom.xml",
                "<dependency><artifactId>mylib</artifactId>"
                "<version>1.2.3&#13;</version></dependency>",
            ),
            (
                "pom.xml",
                "<dependency><artifactId>mylib</artifactId>"
                "<version>1.2.3\x00</version></dependency>",
            ),
            ("build.gradle", 'implementation "com.acme:mylib:1.2.3\n"'),
            ("build.gradle", "implementation 'com.acme:mylib:1.2.3\r'"),
            ("build.gradle.kts", 'implementation("com.acme:mylib:1.2.3\x00")'),
            ("pyproject.toml", 'dependencies = ["mylib==1.2.3\n"]'),
            ("pyproject.toml", "dependencies = ['mylib==1.2.3\r']"),
            ("pyproject.toml", 'dependencies = ["mylib==1.2.3\x00"]'),
            ("package.json", '{"dependencies":{"mylib":"1.2.3\\n"}}'),
            ("package.json", '{"dependencies":{"mylib":"1.2.3\\r"}}'),
            ("package.json", '{"dependencies":{"mylib":"1.2.3\\u0000"}}'),
        )
        for filename, text in samples:
            with self.subTest(filename=filename):
                with self.assertRaises(ValueError):
                    read_dependency_pin(filename, text, "mylib")

    def test_near_name_is_not_a_match(self) -> None:
        pom = (
            "<dependency><artifactId>mylib-extra</artifactId>"
            "<version>1.2.3</version></dependency>"
        )
        gradle = 'implementation "com.acme:mylib-extra:1.2.3"\n'
        pyproject = 'dependencies = ["mylib-extra==1.2.3"]\n'
        package = '{"dependencies":{"mylib-extra":"1.2.3"}}'
        for filename, text in (
            ("pom.xml", pom),
            ("build.gradle", gradle),
            ("pyproject.toml", pyproject),
            ("package.json", package),
        ):
            with self.subTest(filename=filename):
                with self.assertRaises(ValueError) as caught:
                    read_dependency_pin(filename, text, "mylib")
                self.assertIn("mylib", str(caught.exception))

    def test_package_json_returns_the_dependency_string(self) -> None:
        self.assertEqual(
            read_dependency_pin(
                "package.json",
                '{"dependencies":{"embabel":"1.2.3"}}',
                "embabel",
            ),
            "1.2.3",
        )
        self.assertEqual(
            read_dependency_pin(
                "package.json",
                '{"dependencies":{"embabel":"^1.2.3"},"devDependencies":{"embabel":"9.9.9"}}',
                "embabel",
            ),
            "^1.2.3",
        )
        with self.assertRaises(ValueError) as caught:
            read_dependency_pin(
                "package.json",
                '{"dependencies":{"embabel":1}}',
                "embabel",
            )
        self.assertIn("embabel", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
