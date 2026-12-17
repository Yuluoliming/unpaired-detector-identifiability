"""Shape targets: constrain the WHOLE mass line shape, not just the core width.

WHY THIS EXISTS
---------------
The first anchor fit matched only `soft_core_sigma` (a Gaussian-weighted core
width). Validation against real data then showed the simulator was 2.7x too
broad and 6.5x too heavy in the tails at J/psi: the mixture density had six
components with the scale bound at 0.35 and NOTHING in the objective to stop
the tail components from wandering. A single moment cannot pin a distribution.

THE FIX
-------
Match the background-subtracted *cumulative fraction* inside a ladder of mass
windows around the PDG mass, at offsets c_k * sigma_meas with
    c_k = 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0
These fractions are a monotone encoding of the full line shape: the small-c
windows pin the core, the large-c windows (c = 5, 8) pin the tails.

Differentiability is obtained with a smoothed indicator
    frac_k = mean( 0.5 * (1 + tanh((delta_k - |m - m0|) / w)) )
which is a smooth surrogate for "fraction inside delta_k" and has stable
gradients. Comparison is done in logit space so that the small tail fractions
carry as much weight as the near-unity core fractions.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HISTS = Path(r"D:\otus_program_data\dimuon_anchor\hists") / "anchor_mass_hists.npz"
_SUFFIX = __import__("os").environ.get("ANCHOR_SUFFIX", "")
SUMMARY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / f"summary{_SUFFIX}.json"

ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
PT_EDGES = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0])
N_ETA = len(ETA_EDGES) - 1
N_PT = len(PT_EDGES) - 1
C_FRACS = (0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0)
MIN_WINDOW = 20_000


def _bin_of(v, edges, nmax):
    return int(np.clip(np.searchsorted(edges, v, side="right") - 1, 0, nmax - 1))


def load_shape_targets() -> dict:
    """{(region, ieta, ipt): {'sigma': s, 'fracs': [...], 'n': n}}"""
    summ = json.loads(SUMMARY.read_text(encoding="utf-8"))
    hz = np.load(HISTS)
    targets: dict = {}
    for region, spec in summ["regions"].items():
        key = f"h_{region}"
        if key not in hz:
            continue
        h = hz[key]                       # (n_m, n_eta, n_pt)
        edges = hz[f"m_edges_{region}"]
        centers = 0.5 * (edges[:-1] + edges[1:])
        pdg = spec["inclusive"]["fit"]["mu"] if spec["inclusive"].get("fit") else None
        for s in spec["slices"]:
            if not s.get("usable") or s["n_window"] < MIN_WINDOW:
                continue
            f = s["fit"]
            sigma = float(f["sigma"])
            if not np.isfinite(sigma) or sigma <= 0:
                continue
            ieta = _bin_of(0.5 * (s["abseta"][0] + s["abseta"][1]), ETA_EDGES, N_ETA)
            ipt = _bin_of(0.5 * (s["apt"][0] + s["apt"][1]), PT_EDGES, N_PT)
            counts = h[:, ieta, ipt].astype(np.float64)
            # background from the extreme bins of the stored window
            nb = max(3, len(counts) // 8)
            bkg = float(np.median(np.r_[counts[:nb], counts[-nb:]]))
            sig = np.clip(counts - bkg, 0.0, None)
            if sig.sum() <= 0:
                continue
            # centre the ladder on the fitted mean (the anchor's own reference)
            mu = float(f["mu"])
            fracs = []
            for c in C_FRACS:
                d = c * sigma
                inside = (centers >= mu - d) & (centers <= mu + d)
                fracs.append(float(sig[inside].sum() / sig.sum()))
            if not all(0.0 < x <= 1.0 for x in fracs):
                continue
            # QUALITY FILTER -- the background subtraction is a crude sideband
            # estimate; in low-statistics slices it fails and leaves a pedestal
            # that would be baked into the response model as an artefact.
            if any(b <= a for a, b in zip(fracs, fracs[1:])):
                continue                      # fractions must increase with c
            if not (0.45 < fracs[1] < 0.85):
                continue                      # ~68% expected for a clean Gaussian core
            if fracs[2] > 0.995:
                continue                      # 1.5 sigma cannot already contain everything
            targets[(region, ieta, ipt)] = {"sigma": sigma, "mu": mu,
                                            "fracs": fracs, "n": int(s["n_window"])}
    return targets


def smoothed_fracs(m, m0, sigma, w_frac=0.15):
    """Torch: smoothed cumulative fractions at c_k * sigma (differentiable)."""
    import torch
    d = (m - m0).abs()
    out = []
    for c in C_FRACS:
        delta = c * sigma
        w = w_frac * sigma
        out.append(0.5 * (1.0 + torch.tanh((delta - d) / w)).mean())
    return torch.stack(out)


def logit(x, eps=1e-5):
    import torch
    x = x.clamp(eps, 1.0 - eps)
    return torch.log(x) - torch.log1p(-x)


# --------------------------------------------------------------------------- #
# peak-position-only targets
# --------------------------------------------------------------------------- #
# A wide resonance cannot supply a RESOLUTION target: the mass shape is
# degenerate with the background and with QED final-state radiation. Its fitted
# PEAK POSITION, however, is a clean constraint on the momentum scale, and that
# is exactly what a resonance is good for.
#
# This was found the hard way: the Z produced zero training bins because its
# usable slices fail the "clean Gaussian core" ladder (fracs[1] = 0.23-0.33
# against a required > 0.45), the loss silently skipped the region, and the
# pipeline kept claiming a J/psi + Z training set. The Z now contributes the one
# thing it can constrain.
POSITION_ONLY_REGIONS = ("z",)


def load_position_targets() -> dict:
    """{(region, ieta, ipt): {'mu', 'sigma', 'n'}} for position-only regions."""
    summ = json.loads(SUMMARY.read_text(encoding="utf-8"))
    targets: dict = {}
    for region in POSITION_ONLY_REGIONS:
        spec = summ["regions"].get(region)
        if not spec:
            continue
        for s in spec.get("slices", []):
            if not s.get("usable") or s["n_window"] < MIN_WINDOW:
                continue
            f = s.get("fit") or {}
            mu, sigma = float(f.get("mu", np.nan)), float(f.get("sigma", np.nan))
            if not (np.isfinite(mu) and np.isfinite(sigma) and sigma > 0):
                continue
            ieta = _bin_of(0.5 * (s["abseta"][0] + s["abseta"][1]), ETA_EDGES, N_ETA)
            ipt = _bin_of(0.5 * (s["apt"][0] + s["apt"][1]), PT_EDGES, N_PT)
            targets[(region, ieta, ipt)] = {"mu": mu, "sigma": sigma,
                                            "n": int(s["n_window"])}
    return targets
