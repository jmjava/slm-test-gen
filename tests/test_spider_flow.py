"""One spider hit becomes one training candidate only after every gate."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slm_test_gen.spider.flow import admit_candidate

SHA = "0123456789abcdef0123456789abcdef01234567"
SOURCE = (
    "import com.example.Client; "
    "class Bag { void run() { Client client = new Client(); client.run(); } }"
)
BUILD = '{"dependencies":{"embabel":"1.2.3"}}'


def _hit() -> dict[str, str]:
    return {
        "sha": SHA,
        "path": "src/Bag.java",
        "repository": "acme/app",
        "source": SOURCE,
    }


class SpiderFlowTest(unittest.TestCase):
    def test_a_clean_hit_writes_the_sha_and_the_span(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = admit_candidate(
                _hit(),
                concept="Client",
                instruction="Write a caller.",
                license_payload={"license": {"spdx_id": "MIT"}},
                build_text=BUILD,
                library="embabel",
                spec="[1.2,1.3)",
                fork=False,
                mirror_url="",
                suffix=".java",
                root=root,
                name="caller-1",
            )
            payload = json.loads((dest / "candidate.json").read_text(encoding="utf-8"))
            answer = (dest / "known_good" / "answer.txt").read_text(encoding="utf-8")
        self.assertEqual(payload["source_pin"], SHA)
        self.assertEqual(payload["source_path"], "src/Bag.java")
        self.assertEqual(payload["license"], "MIT")
        self.assertEqual(payload["version"], "1.2.3")
        self.assertEqual(payload["split"], "training")
        self.assertIn("client.run()", answer)
        self.assertIn("import com.example.Client;", answer)
        self.assertNotIn("Copyright", answer)

    def test_a_multiline_source_writes_nothing(self) -> None:
        hit = _hit()
        hit["source"] = SOURCE + "\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                admit_candidate(
                    hit,
                    concept="Client",
                    instruction="Write a caller.",
                    license_payload={"license": {"spdx_id": "MIT"}},
                    build_text=BUILD,
                    library="embabel",
                    spec="[1.2,1.3)",
                    fork=False,
                    mirror_url="",
                    suffix=".java",
                    root=root,
                    name="caller-1",
                )
            self.assertEqual(list(root.iterdir()), [])

    def test_a_fork_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                admit_candidate(
                    _hit(),
                    concept="Client",
                    instruction="Write a caller.",
                    license_payload={"license": {"spdx_id": "MIT"}},
                    build_text=BUILD,
                    library="embabel",
                    spec="[1.2,1.3)",
                    fork=True,
                    mirror_url="",
                    suffix=".java",
                    root=root,
                    name="caller-1",
                )
            self.assertEqual(list(root.iterdir()), [])

    def test_an_unlicensed_payload_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                admit_candidate(
                    _hit(),
                    concept="Client",
                    instruction="Write a caller.",
                    license_payload={"license": None},
                    build_text=BUILD,
                    library="embabel",
                    spec="[1.2,1.3)",
                    fork=False,
                    mirror_url="",
                    suffix=".java",
                    root=root,
                    name="caller-1",
                )
            self.assertEqual(list(root.iterdir()), [])
