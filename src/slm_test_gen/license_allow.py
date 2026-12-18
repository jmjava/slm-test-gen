"""Keep a third-party caller only for a known SPDX id.

require_license returns MIT, Apache-2.0, BSD-2-Clause, or BSD-3-Clause
unchanged. A non-string, a blank id, or any other id raises ValueError
before a row can be stored. The license text is not recorded.
"""

from __future__ import annotations

ALLOWED_SPDX = frozenset({
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
})


def require_license(spdx_id: str) -> str:
    """Return an allowed SPDX id unchanged.

    A non-string, a blank id, or any other id raises ValueError. The
    check finishes before a caller row is stored. The id is not rewritten.
    """
    if not isinstance(spdx_id, str):
        raise ValueError("SPDX id must be a string")
    if spdx_id.strip() == "":
        raise ValueError("SPDX id is blank")
    if spdx_id not in ALLOWED_SPDX:
        raise ValueError("SPDX id is not allowed")
    return spdx_id
