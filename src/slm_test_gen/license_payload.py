"""Read an SPDX id from a GitHub license payload.

read_spdx returns that id when the payload is a dict, license is a dict,
and spdx_id is a non-empty string with no newline, carriage return, or NUL.
A missing license, a null license, or a missing spdx_id is unlicensed.
The id is not checked against an allowlist.
"""

from __future__ import annotations

_FORBIDDEN = frozenset("\n\r\x00")


def read_spdx(payload: object) -> str:
    """Return the SPDX id from a GitHub license payload.

    ``payload`` is already a dict. The id is returned unchanged when
    ``payload["license"]`` is a dict and ``spdx_id`` is a non-empty string
    with no newline, carriage return, or NUL.

    A payload that is not a dict raises ValueError. A missing license key,
    a null license, or a missing spdx_id raises ValueError and the message
    says unlicensed. The id is not checked against an allowlist.
    """
    if not isinstance(payload, dict):
        raise ValueError("license payload must be a dict")
    if "license" not in payload or payload["license"] is None:
        raise ValueError("repository is unlicensed")
    license_info = payload["license"]
    if not isinstance(license_info, dict):
        raise ValueError("license must be a dict")
    if "spdx_id" not in license_info or license_info["spdx_id"] is None:
        raise ValueError("repository is unlicensed")
    spdx_id = license_info["spdx_id"]
    if not isinstance(spdx_id, str):
        raise ValueError("spdx_id must be a string")
    if spdx_id == "":
        raise ValueError("spdx_id must be a non-empty string")
    if any(character in _FORBIDDEN for character in spdx_id):
        raise ValueError("spdx_id must not contain a newline, carriage return, or NUL")
    return spdx_id
