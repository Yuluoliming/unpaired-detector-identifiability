# -*- coding: utf-8 -*-
"""World building, pseudo-data copies and window weights for the T8a-r3 ladder.

A ladder world is a set of donor muon pairs prepared so that the identity step
(S0 / Z0) reproduces the O chain bitwise: the world carries its own FSR kernel
entry, the O chain runs on the dressed four-vectors, and the identity step
rebuilds the undressed pair and applies the same entry.  Every random draw is
keyed by the source event (R18), so the step-to-step differences contain no
extra Monte Carlo noise.
"""
from __future__ import annotations

import numpy as np

from ..anchors import cells as cellgrid
from ..truth.embed import classify
from ..truth.rebuild import kin_from_muons, mass_of, muons_from_kinematics, rebuild_at_mass_4vec
from .keyed_rng import event_key, normals
from .keyedchain import four_array, four_dict, sample_entries_keyed
from .pseudo import acceptance_mask

__all__ = [
    "build_world",
    "pseudo_copy",
    "window_weights",
    "background_pairs",
]


def build_world(pt1, eta1, phi1, q1, pt2, eta2, phi2, q2, weight, keys, region,
                kernel, fallback=None, mass=None):
    """Donor pairs (rebuilt at their own mass) dressed with their own kernel entry.

    The stored truth pair is already the pair rebuilt at the resonance mass (V6
    convention), so the four-vectors are built from its kinematics and the
    world entry k_w is drawn once per pair (rep 0, purpose world_kernel).
    """
    from ..truth.rebuild import MASSES

    pt1 = np.asarray(pt1, dtype=np.float64)
    pt2 = np.asarray(pt2, dtype=np.float64)
    m0 = MASSES[region] if mass is None else float(mass)
    # V6 truth is defined as the pair rebuilt at the resonance mass; the donor
    # four-vectors must be that same rebuilt object (the identity step rebuilds
    # the stored kinematics again), not a mass-hypothesis reconstruction.
    r1, r2 = rebuild_at_mass_4vec(pt1, eta1, phi1, pt2, eta2, phi2, m0)
    v1 = four_array(r1)
    v2 = four_array(r2)
    onia_pt = np.hypot(pt1 * np.cos(phi1) + pt2 * np.cos(phi2),
                       pt1 * np.sin(phi1) + pt2 * np.sin(phi2))
    entries, n_fallback = sample_entries_keyed(kernel, onia_pt, keys, 0,
                                               purpose="world_kernel",
                                               fallback=fallback)
    t1, t2 = kernel.apply_entries(v1, v2, entries)
    m = mass_of({k: four_dict(t1)[k] + four_dict(t2)[k]
                 for k in ("px", "py", "pz", "e")})
    return {"mu1": four_dict(t1), "mu2": four_dict(t2),
            "entries": entries, "n_fallback": int(n_fallback),
            "onia_pt": onia_pt, "mass": m, "weight": np.asarray(weight, dtype=np.float64),
            "keys": np.asarray(keys, dtype=np.uint64),
            "q1": np.asarray(q1, dtype=np.float64),
            "q2": np.asarray(q2, dtype=np.float64)}


def pseudo_copy(mu1, mu2, q1, q2, keys, model, *, rep=0, purpose1="pseudo_mu1",
                purpose2="pseudo_mu2"):
    """One B0 copy of the world pairs with acceptance mask (the pseudo data R)."""
    import torch

    k1 = kin_from_muons(mu1)
    k2 = kin_from_muons(mu2)
    z1 = normals(keys, rep, purpose1)
    z2 = normals(keys, rep, purpose2)
    with torch.no_grad():
        o1 = model(q=torch.as_tensor(np.asarray(q1), dtype=torch.float32),
                   pt=torch.as_tensor(k1["pt"], dtype=torch.float32),
                   eta=torch.as_tensor(k1["eta"], dtype=torch.float32),
                   phi=torch.as_tensor(k1["phi"], dtype=torch.float32),
                   z=torch.as_tensor(z1, dtype=torch.float32))
        o2 = model(q=torch.as_tensor(np.asarray(q2), dtype=torch.float32),
                   pt=torch.as_tensor(k2["pt"], dtype=torch.float32),
                   eta=torch.as_tensor(k2["eta"], dtype=torch.float32),
                   phi=torch.as_tensor(k2["phi"], dtype=torch.float32),
                   z=torch.as_tensor(z2, dtype=torch.float32))
    pt1 = o1["pt_reco"].cpu().numpy().astype(np.float64)
    eta1 = o1["eta_reco"].cpu().numpy().astype(np.float64)
    phi1 = o1["phi_reco"].cpu().numpy().astype(np.float64)
    pt2 = o2["pt_reco"].cpu().numpy().astype(np.float64)
    eta2 = o2["eta_reco"].cpu().numpy().astype(np.float64)
    phi2 = o2["phi_reco"].cpu().numpy().astype(np.float64)
    mask = acceptance_mask(pt1, eta1, pt2, eta2)
    m = mass_of({k: muons_from_kinematics(pt1, eta1, phi1)[k]
                 + muons_from_kinematics(pt2, eta2, phi2)[k]
                 for k in ("px", "py", "pz", "e")})
    return {"pt1": pt1, "eta1": eta1, "phi1": phi1,
            "pt2": pt2, "eta2": eta2, "phi2": phi2,
            "q1": np.asarray(q1, dtype=np.float64),
            "q2": np.asarray(q2, dtype=np.float64),
            "mass": m, "accepted": mask}


def window_weights(m, region, sigma, *, variant="nominal", mass=None):
    """+1 inside the peak, the sideband weight inside the sidebands, 0 outside."""
    res = classify(m, region, sigma, variant=variant, mass=mass)
    w = np.zeros(np.asarray(m).shape, dtype=np.float64)
    w[res["in_peak"]] = 1.0
    w[res["in_sideband"]] = res["sideband_weight"]
    return w, res


def background_pairs(mu1, mu2, q1, q2, keys, region, rng, n_target, *,
                     mass_lo, mass_hi, max_tries=None):
    """Cross-event opposite-charge pairs with a mass inside [mass_lo, mass_hi).

    The pairs are drawn from the world muons themselves (same pT spectrum as the
    signal), which is the ladder analogue of the T8a E-bkg sample: a smooth
    combinatorial template normalised per cell by the data S/B.
    """
    k1 = kin_from_muons(mu1)
    k2 = kin_from_muons(mu2)
    n = k1["pt"].size
    if max_tries is None:
        max_tries = 200 * int(n_target) + 10000
    out = {k: [] for k in ("pt1", "eta1", "phi1", "pt2", "eta2", "phi2", "q1", "q2", "mass", "keys")}
    got = 0
    tries = 0
    while got < n_target and tries < max_tries:
        batch = max(20000, 4 * (n_target - got))
        i = rng.integers(0, n, batch)
        j = rng.integers(0, n, batch)
        ok = keys[i] != keys[j]
        i, j = i[ok], j[ok]
        ok = q1[i] * q2[j] < 0
        i, j = i[ok], j[ok]
        if i.size == 0:
            tries += batch
            continue
        m = mass_of({k: muons_from_kinematics(k1["pt"][i], k1["eta"][i], k1["phi"][i])[k]
                     + muons_from_kinematics(k2["pt"][j], k2["eta"][j], k2["phi"][j])[k]
                     for k in ("px", "py", "pz", "e")})
        sel = (m >= mass_lo) & (m < mass_hi)
        i, j, m = i[sel], j[sel], m[sel]
        take = min(m.size, n_target - got)
        out["pt1"].append(k1["pt"][i[:take]])
        out["eta1"].append(k1["eta"][i[:take]])
        out["phi1"].append(k1["phi"][i[:take]])
        out["pt2"].append(k2["pt"][j[:take]])
        out["eta2"].append(k2["eta"][j[:take]])
        out["phi2"].append(k2["phi"][j[:take]])
        out["q1"].append(q1[i[:take]])
        out["q2"].append(q2[j[:take]])
        out["mass"].append(m[:take])
        out["keys"].append(_pair_keys(keys[i[:take]], keys[j[:take]]))
        got += int(take)
        tries += batch
    res = {k: (np.concatenate(v) if v else np.empty(0)) for k, v in out.items()}
    res["n_target"] = int(n_target)
    res["n_drawn"] = int(got)
    res["tries"] = int(tries)
    return res


def _pair_keys(a, b):
    """Deterministic uint64 key of a cross-event pair (order insensitive)."""
    from .keyed_rng import _mix  # splitmix64 finaliser

    x = np.asarray(a, dtype=np.uint64)
    y = np.asarray(b, dtype=np.uint64)
    lo = np.minimum(x, y)
    hi = np.maximum(x, y)
    with np.errstate(over="ignore"):
        return _mix(lo) ^ _mix(hi + np.uint64(0x9E3779B97F4A7C15))
