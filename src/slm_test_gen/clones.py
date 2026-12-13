"""File near-copy checks for the training side and the exam side.

Surface similarity follows The Stack: 5-grams, MinHash with 256 permutations,
then exact Jaccard. Files above 0.85 are the same item. Whitespace does not
make a second item. A renamed declaration with the same syntax shape is a
semantic clone, which is the check Riddell, Ni, and Cohan run with Dolos.
"""

from __future__ import annotations

import hashlib
import random
import re
from pathlib import Path

from slm_test_gen.syntax import _parser

NGRAM = 5
PERMUTATIONS = 256
JACCARD = 0.85
MIN_TOKENS = 10
_MERSENNE = (1 << 61) - 1
_TOKEN = re.compile(r"[A-Za-z0-9_]+")
_PERMS = None
_SHAPE_SKIP = {"comment", "line_comment", "block_comment"}
_IDENT = {"identifier", "type_identifier", "simple_identifier", "property_identifier"}


def files_too_close(left: str, right: str, *, suffix: str = "") -> bool:
    """True when a training file would teach the exam file."""
    if not left.strip() or not right.strip():
        return False
    left_tokens = _TOKEN.findall(left)
    right_tokens = _TOKEN.findall(right)
    if left_tokens and left_tokens == right_tokens:
        return True
    if len(left_tokens) >= MIN_TOKENS and len(right_tokens) >= MIN_TOKENS:
        if jaccard(_shingles(left_tokens), _shingles(right_tokens)) > JACCARD:
            return True
    return _same_shape(left, right, suffix)


def jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def minhash_jaccard(left: str, right: str) -> float:
    """Estimated Jaccard from 256 MinHash permutations. 1.0 when the signatures match."""
    left_grams = _shingles(_TOKEN.findall(left))
    right_grams = _shingles(_TOKEN.findall(right))
    if not left_grams or not right_grams:
        return 0.0
    left_sig = _signature(left_grams)
    right_sig = _signature(right_grams)
    same = sum(1 for one, two in zip(left_sig, right_sig) if one == two)
    return same / PERMUTATIONS


def _shingles(tokens: list[str]) -> set[str]:
    if len(tokens) < NGRAM:
        return set()
    return {" ".join(tokens[index : index + NGRAM]) for index in range(len(tokens) - NGRAM + 1)}


def _signature(shingles: set[str]) -> list[int]:
    perms = _permutations()
    hashed = [_hash32(item) for item in shingles]
    signature = []
    for scale, shift in perms:
        best = _MERSENNE
        for value in hashed:
            mixed = (scale * value + shift) % _MERSENNE
            if mixed < best:
                best = mixed
        signature.append(best)
    return signature


def _permutations() -> list[tuple[int, int]]:
    global _PERMS
    if _PERMS is None:
        rng = random.Random(20261213)
        _PERMS = [
            (rng.randrange(1, _MERSENNE), rng.randrange(0, _MERSENNE))
            for _ in range(PERMUTATIONS)
        ]
    return _PERMS


def _hash32(text: str) -> int:
    digest = hashlib.sha1(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _same_shape(left: str, right: str, suffix: str) -> bool:
    suffixes = [suffix] if suffix else [".java", ".kt", ".py", ".ts", ".js"]
    for item in suffixes:
        if not item:
            continue
        left_shape = _shape(left, item)
        right_shape = _shape(right, item)
        if left_shape is None or right_shape is None:
            continue
        if len(left_shape) < 8 or len(right_shape) < 8:
            continue
        if left_shape == right_shape:
            return True
    return False


def _shape(text: str, suffix: str) -> tuple[str, ...] | None:
    parser = _parser(suffix)
    if parser is None:
        return None
    tree = parser.parse(text.encode("utf-8"))
    if tree.root_node.has_error:
        return None
    pieces: list[str] = []

    def walk(node) -> None:
        if node.type in _SHAPE_SKIP:
            return
        if node.type in _IDENT:
            pieces.append("ID")
            return
        if node.child_count == 0:
            pieces.append(node.type)
            return
        pieces.append(node.type)
        for child in node.children:
            walk(child)

    walk(tree.root_node)
    return tuple(pieces)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")
