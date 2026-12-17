# -*- coding: utf-8 -*-
"""Single source of truth for the residual-caliber definitions (T7b S1).

PREREG_G2 v1.1 section 2 defines four calibers.  Every component that selects
rows (training, evaluation, golden values, baseline parameters) must obtain its
row mask from this module and must not hard-code the conditions elsewhere.

Definitions (PREREG_G2 v1.1 section 2, PLAN_v1.5 D33):

===========  ==========================  =====================================
caliber      condition                   usage
===========  ==========================  =====================================
A            (none)                      legacy tail definition A (dR < 0.1
                                          dataset), historical comparison only
B            pass_dxy == 1               legacy baseline definition B, historical
                                          comparison only
Aprime       dR < 0.01                   tail definition A' (sensitivity only,
                                          reported for C1, not part of the
                                          selection decision)
Bprime       dR < 0.01 and pass_dxy == 1 the T7b default (training, val, test,
                                          cross-process, all metrics)
===========  ==========================  =====================================

The dR column is the derived-dataset column dR = DeltaR(reco muon, gen muon)
(dtype float32 in sim12353_muons_v1 and sim1235x_muons_full_v1).  The comparison
dR < DR_MAX_PRIME is evaluated in float64 on the stored float32 value: a stored
value of 0.0099999998 (float32 nearest to 0.01) is below 0.01 exactly and is
kept.  This is recorded in every consumer's metadata.

Rows with a non-finite dR never satisfy dR < 0.01 and are removed by the prime
calibers; the non-prime calibers ignore the dR column entirely.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

__all__ = [
    "CALIBERS",
    "CALIBER_ORDER",
    "DEFAULT_CALIBER",
    "DR_MAX_PRIME",
    "caliber_ids",
    "describe",
    "normalise",
    "mask",
    "mask_from_mapping",
    "n_removed_by_prime",
]

DR_MAX_PRIME = 0.01
"""Maximum DeltaR(reco, gen) for the prime calibers (PREREG_G2 v1.1 section 2)."""

DEFAULT_CALIBER = "Bprime"

CALIBER_ORDER = ("A", "B", "Aprime", "Bprime")

CALIBERS: dict[str, dict[str, Any]] = {
    "A": {
        "id": "A",
        "dR_max": None,
        "pass_dxy": False,
        "definition": "all rows (no |dxy| cut, no dR cut); legacy tail definition A",
        "role": "historical comparison",
    },
    "B": {
        "id": "B",
        "dR_max": None,
        "pass_dxy": True,
        "definition": "pass_dxy == 1 (|dxy| < 0.05 cm); legacy baseline definition B",
        "role": "historical comparison",
    },
    "Aprime": {
        "id": "Aprime",
        "dR_max": DR_MAX_PRIME,
        "pass_dxy": False,
        "definition": "dR < 0.01 (no |dxy| cut); tail definition A'",
        "role": "tail sensitivity only, not part of the selection decision",
    },
    "Bprime": {
        "id": "Bprime",
        "dR_max": DR_MAX_PRIME,
        "pass_dxy": True,
        "definition": "dR < 0.01 and pass_dxy == 1; the T7b default for all data and metrics",
        "role": "default (training, val, test, cross-process)",
    },
}


def caliber_ids() -> tuple[str, ...]:
    """Caliber identifiers in a stable display order."""
    return CALIBER_ORDER


def normalise(name: str) -> str:
    """Map a user-supplied caliber name to its canonical identifier.

    Accepted spellings: A, B, Aprime, Bprime (case-insensitive, with quote,
    underscore and space characters ignored), e.g. "B'", "B_PRIME", "bprime"
    all map to "Bprime".
    """
    if not isinstance(name, str):
        raise TypeError(f"caliber name must be a string, got {type(name).__name__}")
    raw = name.strip().lower()
    if raw.count("'") > 1:
        raise ValueError(f"unknown caliber {name!r}")
    key = raw.replace("'", "").replace("_", "").replace(" ", "")
    if key in ("a", "b") and (raw.endswith("'") or "prime" in raw):
        key += "prime"
    aliases = {
        "a": "A",
        "b": "B",
        "aprime": "Aprime",
        "bprime": "Bprime",
    }
    try:
        return aliases[key]
    except KeyError as exc:
        raise ValueError(
            f"unknown caliber {name!r}; expected one of {', '.join(CALIBER_ORDER)}"
        ) from exc


def describe(caliber: str) -> dict[str, Any]:
    """Machine-readable description of one caliber."""
    cid = normalise(caliber)
    spec = dict(CALIBERS[cid])
    spec["mask_rule"] = _mask_rule_text(spec)
    spec["dR_comparison"] = (
        None if spec["dR_max"] is None else "float64(dR) < %.2f" % float(spec["dR_max"])
    )
    return spec


def _mask_rule_text(spec: Mapping[str, Any]) -> str:
    parts = []
    if spec.get("dR_max") is not None:
        parts.append("dR < %.2f" % float(spec["dR_max"]))
    if spec.get("pass_dxy"):
        parts.append("pass_dxy == 1")
    return " and ".join(parts) if parts else "all rows"


def mask(
    caliber: str,
    *,
    dR: Any = None,
    pass_dxy: Any = None,
    n_rows: int | None = None,
) -> np.ndarray:
    """Boolean row mask for one caliber.

    Parameters
    ----------
    caliber:
        One of the caliber identifiers (see normalise).
    dR:
        DeltaR(reco, gen) column; required for the prime calibers.
    pass_dxy:
        pass_dxy column (0/1); required for the calibers with a dxy cut.
    n_rows:
        Optional expected number of rows; when given, every provided column
        must have exactly this length (guards against silent broadcasting).
    """
    cid = normalise(caliber)
    spec = CALIBERS[cid]
    lengths = []
    if dR is not None:
        lengths.append(int(np.asarray(dR).size))
    if pass_dxy is not None:
        lengths.append(int(np.asarray(pass_dxy).size))
    if n_rows is not None:
        lengths.append(int(n_rows))
    if not lengths:
        raise ValueError("mask() needs at least one of dR, pass_dxy or n_rows")
    if len(set(lengths)) != 1:
        raise ValueError(f"column lengths differ: {lengths}")

    out = np.ones(lengths[0], dtype=bool)
    if spec["dR_max"] is not None:
        if dR is None:
            raise ValueError(f"caliber {cid!r} requires the dR column")
        out &= np.asarray(dR, dtype=np.float64) < float(spec["dR_max"])
    if spec["pass_dxy"]:
        if pass_dxy is None:
            raise ValueError(f"caliber {cid!r} requires the pass_dxy column")
        out &= np.asarray(pass_dxy).astype(np.int64) == 1
    return out


def mask_from_mapping(data: Mapping[str, Any], caliber: str) -> np.ndarray:
    """Mask for a dataset mapping that holds dR and/or pass_dxy."""
    cid = normalise(caliber)
    spec = CALIBERS[cid]
    kwargs: dict[str, Any] = {}
    if spec["dR_max"] is not None:
        if "dR" not in data:
            raise KeyError(f"caliber {cid!r} requires a 'dR' column in the dataset")
        kwargs["dR"] = data["dR"]
    if spec["pass_dxy"]:
        if "pass_dxy" not in data:
            raise KeyError(f"caliber {cid!r} requires a 'pass_dxy' column in the dataset")
        kwargs["pass_dxy"] = data["pass_dxy"]
    n_rows = None
    for key in ("event", "gen_pt", "reco_pt"):
        if key in data:
            n_rows = int(np.asarray(data[key]).size)
            break
    return mask(cid, n_rows=n_rows, **kwargs)


def n_removed_by_prime(*, dR: Any, pass_dxy: Any, base_caliber: str = "B") -> dict[str, int]:
    """Row counts removed when tightening base_caliber to its prime version.

    Only meaningful for the pairs (B -> B') and (A -> A').  Returns the base
    count, the prime count, and the number of removed rows.
    """
    base = normalise(base_caliber)
    if base not in ("A", "B"):
        raise ValueError(f"base_caliber must be A or B, got {base!r}")
    prime = base + "prime"
    base_mask = mask(base, dR=dR, pass_dxy=pass_dxy)
    prime_mask = mask(prime, dR=dR, pass_dxy=pass_dxy)
    return {
        "base_caliber": base,
        "prime_caliber": prime,
        "n_base": int(np.count_nonzero(base_mask)),
        "n_prime": int(np.count_nonzero(prime_mask)),
        "n_removed": int(np.count_nonzero(base_mask & ~prime_mask)),
    }
