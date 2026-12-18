"""Record an admitted SPDX id on a caller row.

record_license returns a new dict. The input row is not mutated.
row must be a dict. spdx must pass require_license. The returned dict
has the same keys plus license set to that id. The license text is not
recorded.
"""

from __future__ import annotations

from slm_test_gen.license_allow import require_license


def record_license(row: object, spdx: object) -> dict[str, object]:
    """Return a new dict with license set to an admitted SPDX id.

    The input row is not mutated. A row that is not a dict raises
    ValueError. spdx must pass require_license, which raises ValueError
    for a rejected id such as GPL-3.0. The returned dict has the same
    keys as row, with license set to the id require_license returns.
    """
    if not isinstance(row, dict):
        raise ValueError("row must be a dict")
    admitted = require_license(spdx)
    recorded = dict(row)
    recorded["license"] = admitted
    return recorded
