# -*- coding: utf-8 -*-
"""Shared binning / histogram / fitting helpers for T4 E1.

Definitions (task book E1):
  * mu+ = muon with charge +1 of a pair, mu- = charge -1 (q1 is NOT guaranteed to be mu+).
  * signed-eta bins (c)/(d): edges -2.4,-1.8,-1.2,-0.6,0,0.6,1.2,1.8,2.4   (8 bins)
  * signed-eta bins (a)/(b): edges -2.4,-1.2,0,1.2,2.4                       (4 bins)
  * phi: 12 equal bins over [-pi, pi)  (bin 0 centred at -pi + pi/12)
  * J/psi (c)/(d) additionally split the tagged-muon pT: 3.5-8, 8-40 GeV.
  * mass windows, peak model and fit call: code/t4_anchorfit.py (copied anchor fit).

Histogram layout, per (resonance, charge role):
  hist[im, ieta8, iphi12, ipt]
    im     : index into t4_anchorfit.REGIONS[res]["m_edges"]
    ieta8  : 0..7 signed eta bin
    iphi12 : 0..11 phi bin
    ipt    : J/psi only -> 0 = 3.5-8, 1 = 8-40, 2 = >=40 GeV (slot 2 feeds (a)/(b) only);
             other resonances -> single slot 0.
"""
from __future__ import annotations

import numpy as np

import t4_anchorfit as af
import t4_e1_fitfallback as fb

RES_LIST = ["jpsi", "ups1s", "z"]
ETA8_EDGES = np.array([-2.4, -1.8, -1.2, -0.6, 0.0, 0.6, 1.2, 1.8, 2.4])
ETA4_EDGES = np.array([-2.4, -1.2, 0.0, 1.2, 2.4])
PHI_EDGES = -np.pi + np.arange(13) * (2.0 * np.pi / 12.0)
JPSI_PT_EDGES = np.array([3.5, 8.0, 40.0])
ETA_MAX = 2.4
PT_MIN = {"jpsi": 3.5, "ups1s": 3.5, "z": 20.0}
ETA4_TO_ETA8 = {0: (0, 1), 1: (2, 3), 2: (4, 5), 3: (6, 7)}


def n_pt(res):
    return 3 if res == "jpsi" else 1


def eta8_index(e):
    i = np.searchsorted(ETA8_EDGES, e, side="right") - 1
    return np.where((i >= 0) & (i < 8), i, -1)


def eta4_index(e):
    i = np.searchsorted(ETA4_EDGES, e, side="right") - 1
    return np.where((i >= 0) & (i < 4), i, -1)


def phi_index(p):
    i = np.floor((np.asarray(p, dtype=np.float64) + np.pi) / (2.0 * np.pi / 12.0))
    return np.clip(np.asarray(i, dtype=np.int64), 0, 11)


def pt_index(res, pt):
    pt = np.asarray(pt, dtype=np.float64)
    if res != "jpsi":
        return np.zeros(pt.shape, dtype=np.int64)
    return np.clip(np.searchsorted(JPSI_PT_EDGES, pt, side="right") - 1, 0, 2)


def selection_mask(res, m, pt_p, eta_p, pt_m, eta_m):
    """Both muons |eta|<2.4 and above the resonance pT threshold; OS pairs only."""
    pmin = PT_MIN[res]
    lo, hi = af.M_LO[res], af.M_HI[res]
    return ((m >= lo) & (m < hi)
            & (pt_p > pmin) & (pt_m > pmin)
            & (np.abs(eta_p) < ETA_MAX) & (np.abs(eta_m) < ETA_MAX))


def hist_shape(res):
    return (len(af.REGIONS[res]["m_edges"]) - 1, 8, 12, n_pt(res))


def add_pairs(hist, res, m, pt, eta, phi, sel):
    """Accumulate selected pairs of one role into hist (in place)."""
    if not np.any(sel):
        return
    n_m = hist.shape[0]
    npt = hist.shape[-1]
    im = np.searchsorted(af.REGIONS[res]["m_edges"], m[sel], side="right") - 1
    ie = eta8_index(eta[sel])
    ip = phi_index(phi[sel])
    ipt = pt_index(res, pt[sel])
    ok = (im >= 0) & (im < n_m) & (ie >= 0) & (ipt >= 0)
    flat = ((im[ok] * 8 + ie[ok]) * 12 + ip[ok]) * npt + ipt[ok]
    hist += np.bincount(flat, minlength=n_m * 8 * 12 * npt).reshape(n_m, 8, 12, npt)


def inclusive_counts(res, m, pt_p, eta_p, pt_m, eta_m):
    """Mass histogram over all selected pairs (no charge/phi/eta binning)."""
    keep = selection_mask(res, m, pt_p, eta_p, pt_m, eta_m)
    n_m = len(af.REGIONS[res]["m_edges"]) - 1
    im = np.searchsorted(af.REGIONS[res]["m_edges"], m[keep], side="right") - 1
    ok = (im >= 0) & (im < n_m)
    return np.bincount(im[ok], minlength=n_m)


def bin_definitions(res):
    """Flat list of the E1 bins of one resonance (a/b: 4 eta x 12 phi, c/d: 8 eta x pT cols)."""
    out = []
    for role, cat in (("plus", "a"), ("minus", "b")):
        for ie4 in range(4):
            for ip in range(12):
                out.append({
                    "category": cat, "role": role, "eta_idx": ie4, "phi_idx": ip,
                    "eta_lo": float(ETA4_EDGES[ie4]), "eta_hi": float(ETA4_EDGES[ie4 + 1]),
                    "phi_lo": float(PHI_EDGES[ip]), "phi_hi": float(PHI_EDGES[ip + 1]),
                    "pt_col": None, "pt_lo": None, "pt_hi": None,
                })
    for role, cat in (("plus", "c"), ("minus", "d")):
        for ie8 in range(8):
            for pc in ([None] if res != "jpsi" else [0, 1]):
                out.append({
                    "category": cat, "role": role, "eta_idx": ie8, "phi_idx": None,
                    "eta_lo": float(ETA8_EDGES[ie8]), "eta_hi": float(ETA8_EDGES[ie8 + 1]),
                    "phi_lo": None, "phi_hi": None,
                    "pt_col": pc,
                    "pt_lo": float(JPSI_PT_EDGES[pc]) if pc is not None else None,
                    "pt_hi": float(JPSI_PT_EDGES[pc + 1]) if pc is not None else None,
                })
    return out


def slice_counts(hist, b):
    """1-D mass counts of one bin definition."""
    if b["category"] in ("a", "b"):
        e0, e1 = ETA4_TO_ETA8[b["eta_idx"]]
        return hist[:, e0:e1 + 1, b["phi_idx"], :].sum(axis=(1, 2))
    if b["category"] in ("c", "d"):
        if b.get("pt_col") is None:
            return hist[:, b["eta_idx"], :, :].sum(axis=(1, 2))
        return hist[:, b["eta_idx"], :, b["pt_col"]].sum(axis=1)
    raise ValueError(b["category"])


ALT_KEYS = ("model", "n_window", "converged", "mu", "mu_err", "dm", "dm_err",
            "sigma", "sigma_err", "chi2", "ndf", "chi2_ndf", "error")


def alt_fit(res, counts, tag=""):
    """Cross-check peak fit with the task-book fallback model (see t4_e1_fitfallback)."""
    r = fb.fit_counts(counts, af.REGIONS[res]["m_edges"], res,
                      fit=af.REGIONS[res]["fit"], tag=tag)
    return {k: r[k] for k in ALT_KEYS if k in r}


def fit_all(res, incl, hists, tag):
    """Reference fit + every E1 bin fit of one resonance. Returns (reference, bins)."""
    ref = dict(af.fit_hist(incl, af.REGIONS[res], af.KIND[res],
                           tag="%s/%s/inclusive" % (tag, res), pdg=af.PDG[res]))
    ref_alt = alt_fit(res, incl, tag="%s/%s/inclusive/alt" % (tag, res))
    ref["model"] = "anchor:%s+quadratic" % af.KIND[res]
    ref["alt"] = ref_alt
    out = []
    for b in bin_definitions(res):
        counts = slice_counts(hists[(res, b["role"])], b)
        fit = af.fit_hist(counts, af.REGIONS[res], af.KIND[res],
                          tag="%s/%s/%s/%s/eta%d/phi%s/pt%s" % (
                              tag, res, b["category"], b["role"], b["eta_idx"],
                              b["phi_idx"], b.get("pt_col")),
                          pdg=af.PDG[res])
        d = dict(b)
        d["N"] = float(fit["n_window"])
        d["converged"] = bool(fit["converged"])
        if fit.get("error"):
            d["error"] = fit["error"]
        if "mu" in fit:
            d["mu"], d["mu_err"] = fit["mu"], fit["mu_err"]
            d["sigma"], d["sigma_err"] = fit["sigma"], fit["sigma_err"]
            d["gamma"] = fit["gamma"]
            d["amplitude"] = fit["amplitude"]
            d["yield_events"] = fit["yield_events"]
            if ref.get("converged") and "mu" in ref:
                d["dmm"] = (fit["mu"] - ref["mu"]) / ref["mu"]
                d["dmm_err"] = float(np.hypot(fit["mu_err"], ref["mu_err"]) / ref["mu"])
        if fit.get("quality"):
            d["quality"] = fit["quality"]
        alt = alt_fit(res, counts, tag="%s/%s/%s/%s/eta%d/phi%s/pt%s/alt" % (
            tag, res, b["category"], b["role"], b["eta_idx"],
            b["phi_idx"], b.get("pt_col")))
        d["alt"] = alt
        if alt.get("converged") and ref_alt.get("converged"):
            d["alt"]["dmm"] = (alt["mu"] - ref_alt["mu"]) / ref_alt["mu"]
            d["alt"]["dmm_err"] = float(np.hypot(alt["mu_err"], ref_alt["mu_err"])
                                        / ref_alt["mu"])
        out.append(d)
    return ref, out
