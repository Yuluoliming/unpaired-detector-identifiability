"""Applicability flags for the io_v1 contract.

Flags are recorded, not raised as exceptions: a well-formed row outside the supported
kinematic box still produces a reco value and a non-zero flag. The bit assignment and
the numeric bounds live in schema/io_v1.yaml; this module only names them and checks
that the document still says what this module assumes.

Bit 0  pt below the lower edge      (pt < 3.5 GeV)
Bit 1  pt above the upper edge      (pt > 200 GeV)
Bit 2  |eta| outside the box        (|eta| >= 2.4)
Bit 3  invalid row                  (illegal input, or r_k <= -1 so pT_reco would be
                                     non-positive / non-finite)
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .schema import Schema, load_schema

__all__ = [
    "BIT_PT_BELOW_MIN",
    "BIT_PT_ABOVE_MAX",
    "BIT_ETA_OUTSIDE",
    "BIT_INVALID",
    "N_BITS",
    "bit_values",
    "compute_flags",
    "is_within_validity",
    "describe",
    "VALIDITY_NOTE",
]

BIT_PT_BELOW_MIN = 0
BIT_PT_ABOVE_MAX = 1
BIT_ETA_OUTSIDE = 2
BIT_INVALID = 3
N_BITS = 4

#: Names the yaml document is expected to use for each bit.
EXPECTED_NAMES = {
    BIT_PT_BELOW_MIN: "pt_below_min",
    BIT_PT_ABOVE_MAX: "pt_above_max",
    BIT_ETA_OUTSIDE: "eta_outside",
    BIT_INVALID: "invalid",
}

VALIDITY_NOTE = (
    "defined on generated quantities; outside the box results are returned with "
    "flags set"
)


def bit_values() -> dict[str, int]:
    """Flag bit value by name, as declared in the schema document."""
    return {name: 1 << bit for bit, name in EXPECTED_NAMES.items()}


def _checked_schema(schema: Schema | None) -> Schema:
    s = schema or load_schema()
    names = s.flag_names()
    if names != EXPECTED_NAMES:
        raise RuntimeError(
            "schema/io_v1.yaml flag bit names changed: "
            f"expected {EXPECTED_NAMES}, found {names}. Update validity.py to match."
        )
    return s


def compute_flags(
    pt: Any,
    eta: Any,
    *,
    r_k: Any | None = None,
    invalid: Any = False,
    schema: Schema | None = None,
) -> np.ndarray:
    """Compute the io_v1 flag byte for each row.

    Parameters
    ----------
    pt, eta :
        Generated kinematics, float arrays of equal length.
    r_k :
        Optional residual pT_gen/pT_reco - 1. When given, rows with r_k <= -1 are
        marked invalid (bit 3), matching the inverse-mapping convention.
    invalid :
        Optional boolean array (or scalar) marking rows already known to be illegal.
    """
    s = _checked_schema(schema)
    pt_a = np.asarray(pt, dtype=np.float64)
    eta_a = np.asarray(eta, dtype=np.float64)
    if pt_a.shape != eta_a.shape:
        raise ValueError(f"pt and eta differ in shape: {pt_a.shape} vs {eta_a.shape}")
    flags = np.zeros(pt_a.shape[0], dtype=np.uint8)

    flags[pt_a < s.pt_min_gev] |= np.uint8(1 << BIT_PT_BELOW_MIN)
    flags[pt_a > s.pt_max_gev] |= np.uint8(1 << BIT_PT_ABOVE_MAX)
    flags[np.abs(eta_a) >= s.abs_eta_max] |= np.uint8(1 << BIT_ETA_OUTSIDE)

    bad = np.broadcast_to(np.asarray(invalid, dtype=bool), pt_a.shape).copy()
    if r_k is not None:
        rk = np.asarray(r_k, dtype=np.float64)
        bad |= ~np.isfinite(rk) | (rk <= -1.0)
    flags[bad] |= np.uint8(1 << BIT_INVALID)
    return flags


def is_within_validity(pt: Any, eta: Any, schema: Schema | None = None) -> np.ndarray:
    """Boolean mask: rows inside the declared pT/|eta| box."""
    s = _checked_schema(schema)
    pt_a = np.asarray(pt, dtype=np.float64)
    eta_a = np.asarray(eta, dtype=np.float64)
    return (
        (pt_a >= s.pt_min_gev)
        & (pt_a <= s.pt_max_gev)
        & (np.abs(eta_a) < s.abs_eta_max)
    )


def describe(flags: Any) -> list[list[str]]:
    """Decode flag bytes into the list of set bit names, one list per row."""
    arr = np.atleast_1d(np.asarray(flags))
    return [
        [EXPECTED_NAMES[b] for b in range(N_BITS) if int(value) & (1 << b)]
        for value in arr
    ]
