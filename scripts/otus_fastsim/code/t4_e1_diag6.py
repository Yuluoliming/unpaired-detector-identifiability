# -*- coding: utf-8 -*-
"""Diagnostic 6: compare one per-bin Z histogram with its parent eta slice.

Prints the peak region, the residuals in sigma, and the fit results for the bin, its
parent eta slice and multinomial-thinned copies of the parent.
"""
import os
import sys

import numpy as np
import uproot

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t4_anchorfit as af  # noqa: E402
import t4_e1_common as C  # noqa: E402
import t4_e1_mc as M  # noqa: E402

CACHE = os.path.join(os.environ.get("TEMP", "."), "t4_e1_mc_hist.npz")


def build():
    edges = af.REGIONS["z"]["m_edges"]
    hist = {role: np.zeros(C.hist_shape("z"), dtype=np.int64) for role in ("plus", "minus")}
    incl = np.zeros(edges.size - 1, dtype=np.int64)
    with uproot.open(M.MC) as fh:
        for ch in fh[M.TREE].iterate(expressions=M.BRANCHES, step_size=1000000, library="ak"):
            d = M.select_z(ch)
            m = d["m"]
            if not m.size:
                continue
            im = np.searchsorted(edges, m, side="right") - 1
            ok = (im >= 0) & (im < incl.size)
            incl += np.bincount(im[ok], minlength=incl.size)
            ones = np.ones(m.size, dtype=bool)
            C.add_pairs(hist["minus"], "z", m, d["pt_m"], d["eta_m"], d["phi_m"], ones)
            C.add_pairs(hist["plus"], "z", m, d["pt_p"], d["eta_p"], d["phi_p"], ones)
    np.savez(CACHE, incl=incl, minus=hist["minus"], plus=hist["plus"])
    return incl, hist


def main():
    if os.path.exists(CACHE):
        z = np.load(CACHE)
        incl, hist = z["incl"], {"minus": z["minus"], "plus": z["plus"]}
        print("loaded cache")
    else:
        incl, hist = build()
    edges = af.REGIONS["z"]["m_edges"]
    centers = 0.5 * (edges[:-1] + edges[1:])
    h = hist["minus"]
    bin_ = C.slice_counts(h, {"category": "b", "role": "minus", "eta_idx": 3,
                              "phi_idx": 11, "pt_col": None})
    parent = h[6:8, :, :].sum(axis=(0, 2))  # eta8 6+7 (1.2<|eta|<2.4), all phi
    N = bin_.sum()
    scale = N / parent.sum()
    msk = (centers >= 89.0) & (centers <= 93.0)
    print("m      bin    parent*scale  diff/sigma")
    for c, a, bb in zip(centers[msk], bin_[msk], parent[msk] * scale):
        print("%6.2f %7d %10.1f %12.1f" % (c, a, bb, (a - bb) / np.sqrt(max(bb, 1.0))))
    for lab, cnt in (("bin phi11", bin_), ("parent eta 1.2-2.4", parent)):
        r = af.fit_hist(cnt, af.REGIONS["z"], "voigt", tag=lab, pdg=af.PDG["z"])
        print("%-22s N=%8d mu=%.4f+-%.4f sigma=%.3f gam=%.3f" % (
            lab, r["n_window"], r["mu"], r["mu_err"], r["sigma"], r["gamma"]))
    rng = np.random.default_rng(3)
    mus = []
    for rep in range(15):
        thin = rng.binomial(parent, N / max(parent.sum(), 1))
        r = af.fit_hist(thin, af.REGIONS["z"], "voigt", tag="t%d" % rep, pdg=af.PDG["z"])
        mus.append(r["mu"])
    mus = np.array(mus)
    print("thinned parent to N=%d: mu mean %.4f std %.4f range %.3f..%.3f" % (
        N, mus.mean(), mus.std(), mus.min(), mus.max()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
