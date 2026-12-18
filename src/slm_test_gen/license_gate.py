"""Admit an allowlisted license from a GitHub license payload.

admit_license returns the SPDX id only when the payload has an id and
that id is allowlisted. A payload with no id, or an id that is not
allowlisted, raises ValueError. The allowlist is not copied here.
"""

from __future__ import annotations

from slm_test_gen.license_allow import require_license
from slm_test_gen.license_payload import read_spdx


def admit_license(payload: object) -> str:
    """Return the SPDX id when the payload has an allowlisted id.

    ``read_spdx`` reads the id. ``require_license`` admits it. A null
    license or an id that is not allowlisted raises ValueError. The id
    is returned unchanged.
    """
    return require_license(read_spdx(payload))
