"""Return a version only when it is one exact declared version in range.

in_range does not start a process or open a network connection.
The version is returned unchanged only when require_declared accepts it
and accept_version accepts that version for the spec. Either rejection
raises ValueError.
"""

from __future__ import annotations

from slm_test_gen.version_declared import require_declared
from slm_test_gen.version_range import accept_version


def in_range(version: object, spec: object) -> str:
    """Return ``version`` when it is exact and accepted for ``spec``.

    ``require_declared`` must accept the version, and ``accept_version``
    must accept that version for ``spec``. Either rejection raises
    ValueError. The string is not rewritten.
    """
    declared = require_declared(version)
    return accept_version(declared, spec)
