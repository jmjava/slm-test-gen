"""Admit a scanned caller only when it imports and calls the concept.

``admit_source`` calls ``screen_caller`` and then ``confirm_usage``. It does
not open files or write files.
"""

from __future__ import annotations

from slm_test_gen.parse_confirm import confirm_usage
from slm_test_gen.spider.screen import screen_caller


def admit_source(source: str, concept: str) -> str:
    """Return ``concept`` when the source is clean and uses the concept.

    ``screen_caller`` rejects a private-key line with ``ValueError`` whose
    message is only ``private_key``. ``confirm_usage`` returns ``concept``
    when the source imports it and calls it. An import with no call raises
    ``ValueError``. Nothing is written to a file.
    """
    screened = screen_caller(source)
    return confirm_usage(screened, concept)
