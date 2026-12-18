"""Return a version only when the build file declares one exact version inside a spec.

build_in_range does not start a process or open a network connection. It reads
the declared pin and keeps it only when that pin is one exact version inside
the spec. The parsers are not copied here.
"""

from __future__ import annotations

from slm_test_gen.declared_pin import exact_pin
from slm_test_gen.version_range import accept_version


def build_in_range(text: str, library: str, spec: str) -> str:
    """Return ``library``'s version when ``text`` declares one exact version inside ``spec``.

    ``text`` is package.json text. ``exact_pin`` reads the pin and keeps it
    only when it is one exact version. ``accept_version`` keeps that version
    only when it is inside ``spec``. A caret or other non-exact pin raises
    ValueError. A version outside the spec raises ValueError.
    """
    return accept_version(exact_pin(text, library), spec)
