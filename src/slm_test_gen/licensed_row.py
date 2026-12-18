"""Attach an admitted SPDX id from a payload onto a new caller row.

licensed_row returns a new dict. The input row is not mutated.
admit_license admits the id. record_license stores it. The allowlist
is not copied here.
"""

from __future__ import annotations

from slm_test_gen.license_gate import admit_license
from slm_test_gen.license_record import record_license


def licensed_row(row: object, payload: object) -> dict[str, object]:
    """Return a new row whose license is the SPDX id admitted from payload.

    The input row is not mutated. ``admit_license`` admits the id.
    ``record_license`` stores that id on a copy of row. A GPL-3.0 payload
    or a null license raises ValueError. The allowlist is not copied here.
    """
    return record_license(row, admit_license(payload))
