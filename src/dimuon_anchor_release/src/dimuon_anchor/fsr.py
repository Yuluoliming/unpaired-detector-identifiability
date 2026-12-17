"""Final-state-radiation (FSR) dressing for truth pairs.

The QED prior in work/zpriors/dimuon_zprior_qed.npz stores, per event, the
rest-frame momentum of the muon before radiation (the direct onium daughter)
and of its final copy, plus the radiated photon energy.  The ratio

    x = pstar_post / pstar_pre

is the single-muon radiation kernel.  This module samples that kernel and
applies it to a truth pair:

    * boost the pair to its rest frame with the pair velocity;
    * multiply each muon three-momentum by an independently sampled x
      (direction unchanged), recompute E = sqrt(p^2 + m_mu^2);
    * boost back with the SAME pair velocity.

Keeping the original boost velocity is deliberate: the radiated photons carry
the missing momentum, so the dimuon system's velocity is unchanged by
construction.  With x = 1 everywhere the function returns its inputs
unchanged, bit for bit.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

M_MU = 0.1056583755


def load_kernel(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as fh:
        return json.load(fh)


def kernel_for(kernel: dict, region: str) -> dict:
    if region not in kernel.get("regions", {}):
        raise KeyError(f"no FSR kernel for {region}")
    return kernel["regions"][region]


def sample_x(kernel: dict, region: str, n: int, rng, pt=None) -> np.ndarray:
    """Inverse-CDF sample from the stored empirical quantile table.

    If the region carries pt_bins (each with its own quantile table) and pt is
    given, the draw is conditional on the pair pT.  Kernels without pt_bins
    ignore pt, so the default behaviour is unchanged.
    """
    k = kernel_for(kernel, region)
    u = rng.random(n)
    bins = k.get("pt_bins")
    if pt is not None and bins:
        pt = np.asarray(pt, dtype=np.float64)
        out = np.full(n, np.nan, dtype=np.float64)
        for i, b in enumerate(bins):
            lo, hi = b["pt_range_GeV"]
            sel = (pt >= lo) & ((pt < hi) if i < len(bins) - 1 else (pt <= hi))
            if not np.any(sel):
                continue
            q = np.asarray(b["quantile_grid"], dtype=np.float64)
            x = np.asarray(b["x"], dtype=np.float64)
            out[sel] = np.interp(u[sel], q, x, left=x[0], right=x[-1])
        miss = ~np.isfinite(out)
        if np.any(miss):
            q = np.asarray(k["quantile_grid"], dtype=np.float64)
            x = np.asarray(k["x"], dtype=np.float64)
            out[miss] = np.interp(u[miss], q, x, left=x[0], right=x[-1])
        return out
    q = np.asarray(k["quantile_grid"], dtype=np.float64)
    x = np.asarray(k["x"], dtype=np.float64)
    return np.interp(u, q, x, left=x[0], right=x[-1])


def _boost4(p: dict, beta: np.ndarray, gamma: np.ndarray) -> dict:
    """Boost a four-momentum by beta (same convention as dimuon_anchor.physics)."""
    b2 = np.sum(beta * beta, axis=-1)
    bp = beta[..., 0] * p["px"] + beta[..., 1] * p["py"] + beta[..., 2] * p["pz"]
    safe = np.where(b2 > 0.0, b2, 1.0)
    fac = np.where(b2 > 0.0, (gamma - 1.0) * bp / safe + gamma * p["e"], 0.0)
    return {"px": p["px"] + fac * beta[..., 0],
            "py": p["py"] + fac * beta[..., 1],
            "pz": p["pz"] + fac * beta[..., 2],
            "e": gamma * (p["e"] + bp)}


def pair_mass(mu1: dict, mu2: dict) -> np.ndarray:
    px = mu1["px"] + mu2["px"]; py = mu1["py"] + mu2["py"]
    pz = mu1["pz"] + mu2["pz"]; e = mu1["e"] + mu2["e"]
    return np.sqrt(np.clip(e * e - px * px - py * py - pz * pz, 0.0, None))


def _pair_velocity(mu1: dict, mu2: dict):
    px = mu1["px"] + mu2["px"]; py = mu1["py"] + mu2["py"]
    pz = mu1["pz"] + mu2["pz"]; e = mu1["e"] + mu2["e"]
    m = np.sqrt(np.clip(e * e - px * px - py * py - pz * pz, 1e-12, None))
    beta = np.stack([px / np.maximum(e, 1e-12),
                     py / np.maximum(e, 1e-12),
                     pz / np.maximum(e, 1e-12)], axis=-1)
    # The boost factor must be derived from the same beta that is applied.
    # Scaling beta down while keeping gamma = e/m is not a Lorentz boost and
    # produced pair masses far above the resonance for the highest-pT events.
    b2 = np.clip(np.sum(beta * beta, axis=-1), 0.0, 1.0 - 1e-12)
    gamma = 1.0 / np.sqrt(1.0 - b2)
    return beta, gamma


def dress_pair(mu1: dict, mu2: dict, x1: np.ndarray, x2: np.ndarray,
               same_x: bool = False):
    """Apply per-muon radiation factors in the pair rest frame.

    same_x=True applies x1 to both muons (used by the unit test for the
    velocity invariance); the default is the physical independent draw.
    """
    x1 = np.asarray(x1, dtype=np.float64)
    x2 = x1 if same_x else np.asarray(x2, dtype=np.float64)
    if np.all(x1 == 1.0) and np.all(x2 == 1.0):
        return mu1, mu2
    beta, gamma = _pair_velocity(mu1, mu2)
    r1 = _boost4(mu1, -beta, gamma)
    r2 = _boost4(mu2, -beta, gamma)

    def scale(p, x):
        return {"px": p["px"] * x, "py": p["py"] * x, "pz": p["pz"] * x,
                "e": np.sqrt((p["px"] * x) ** 2 + (p["py"] * x) ** 2
                             + (p["pz"] * x) ** 2 + M_MU ** 2)}

    s1 = scale(r1, x1)
    s2 = scale(r2, x2)
    return _boost4(s1, beta, gamma), _boost4(s2, beta, gamma)


def dress_truth(mu1: dict, mu2: dict, kernel: dict, region: str, rng,
                same_x: bool = False):
    """Sample the kernel and dress a truth pair; returns (mu1, mu2)."""
    n = np.asarray(mu1["px"]).size
    pair_pt = np.sqrt((np.asarray(mu1["px"]) + np.asarray(mu2["px"])) ** 2
                      + (np.asarray(mu1["py"]) + np.asarray(mu2["py"])) ** 2)
    x1 = sample_x(kernel, region, n, rng, pt=pair_pt)
    x2 = x1 if same_x else sample_x(kernel, region, n, rng, pt=pair_pt)
    return dress_pair(mu1, mu2, x1, x2, same_x=same_x)