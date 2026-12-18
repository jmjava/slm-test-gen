"""Return a version only when the build file declares one exact version.

exact_pin does not start a process or open a network connection. It reads
the declared pin and keeps it only when that pin is one exact version.
The version parser and the digit check are not copied here.
"""

from __future__ import annotations

from slm_test_gen.dependency_pin import read_dependency_pin
from slm_test_gen.version_declared import require_declared


def exact_pin(text: str, library: str) -> str:
    """Return ``library``'s version when ``text`` declares one exact version.

    ``text`` is package.json text. ``read_dependency_pin`` reads the pin.
    ``require_declared`` keeps it only when it is one exact version. A caret
    or other non-exact pin raises ValueError. A missing library raises
    ValueError that names the library. The version is returned unchanged.
    """
    return require_declared(read_dependency_pin("package.json", text, library))
