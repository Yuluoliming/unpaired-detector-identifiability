"""Residual parametrisation and its inverse, exactly as declared in io_v1.

    r_k    = pT_gen / pT_reco - 1
    d_eta  = eta_reco - eta_gen
    d_phi  = wrap_to_pi(phi_reco - phi_gen)

Inverse map:

    pT_reco  = pT_gen / (1 + r_k)
    eta_reco = eta_gen + d_eta
    phi_reco = wrap_to_pi(phi_gen + d_phi)

The condition r_k <= -1 is the declared invalid case: it would give a non-positive
reco pT. Callers must raise validity.BIT_INVALID for it and apply the
invalid_output_convention from the schema. Everything here is numpy so the tests can
check the round trip independently of torch.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .schema import fold_phi

__all__ = [
    "INVALID_R_K_MAX",
    "r_k",
    "d_eta",
    "d_phi",
    "residuals",
    "reco_from_residuals",
    "invalid_r_k",
]

#: r_k must stay strictly above this value for a physical reco pT.
INVALID_R_K_MAX = -1.0


def r_k(pt_gen: Any, pt_reco: Any) -> np.ndarray:
    """r_k = pT_gen / pT_reco - 1."""
    pt_g = np.asarray(pt_gen, dtype=np.float64)
    pt_r = np.asarray(pt_reco, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return pt_g / pt_r - 1.0


def d_eta(eta_gen: Any, eta_reco: Any) -> np.ndarray:
    """d_eta = eta_reco - eta_gen."""
    eta_g = np.asarray(eta_gen, dtype=np.float64)
    return np.asarray(eta_reco, dtype=np.float64) - eta_g


def d_phi(phi_gen: Any, phi_reco: Any) -> np.ndarray:
    """d_phi = wrap_to_pi(phi_reco - phi_gen)."""
    phi_g = np.asarray(phi_gen, dtype=np.float64)
    return fold_phi(np.asarray(phi_reco, dtype=np.float64) - phi_g)


def residuals(
    pt_gen: Any,
    eta_gen: Any,
    phi_gen: Any,
    pt_reco: Any,
    eta_reco: Any,
    phi_reco: Any,
) -> dict[str, np.ndarray]:
    """Residual vector (r_k, d_eta, d_phi) built from gen and reco kinematics."""
    return {
        "r_k": r_k(pt_gen, pt_reco),
        "d_eta": d_eta(eta_gen, eta_reco),
        "d_phi": d_phi(phi_gen, phi_reco),
    }


def invalid_r_k(r_k_values: Any) -> np.ndarray:
    """Rows whose r_k is not finite or is <= -1 (non-positive reco pT)."""
    rk = np.asarray(r_k_values, dtype=np.float64)
    return ~np.isfinite(rk) | (rk <= INVALID_R_K_MAX)


def reco_from_residuals(
    pt_gen: Any,
    eta_gen: Any,
    phi_gen: Any,
    r_k_values: Any,
    d_eta_values: Any,
    d_phi_values: Any,
    *,
    invalid_reco_pt: float = 0.0,
) -> dict[str, np.ndarray]:
    """Inverse map, with the invalid convention applied where r_k <= -1.

    Rows with r_k <= -1 get pT_reco = invalid_reco_pt (0 by default) so every returned
    number stays finite; callers still have to raise validity.BIT_INVALID for them.
    """
    pt_g = np.asarray(pt_gen, dtype=np.float64)
    eta_g = np.asarray(eta_gen, dtype=np.float64)
    phi_g = np.asarray(phi_gen, dtype=np.float64)
    rk = np.asarray(r_k_values, dtype=np.float64)
    de = np.asarray(d_eta_values, dtype=np.float64)
    dp = np.asarray(d_phi_values, dtype=np.float64)

    bad = invalid_r_k(rk)
    safe = np.where(bad, 1.0, 1.0 + rk)
    with np.errstate(divide="ignore", invalid="ignore"):
        pt_reco = pt_g / safe
    pt_reco = np.where(bad, invalid_reco_pt, pt_reco)
    eta_reco = eta_g + de
    phi_reco = fold_phi(phi_g + dp)
    return {"pt_reco": pt_reco, "eta_reco": eta_reco, "phi_reco": phi_reco}
