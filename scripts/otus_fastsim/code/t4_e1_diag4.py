# -*- coding: utf-8 -*-
"""Diagnostic 4: is the per-bin peak shift an eta effect?  Fit progressively smaller slices."""
import os
import sys

import numpy as np
import uproot

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t4_anchorfit as af  # noqa: E402
import t4_e1_common as C  # noqa: E402
import t4_e1_mc as M  # noqa: E402


def main():
    edges = af.REGIONS["z"]["m_edges"]
    centers = 0.5 * (edges[:-1] + edges[1:])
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

    def fit(counts, lab):
        r = af.fit_hist(counts, af.REGIONS["z"], "voigt", tag=lab, pdg=af.PDG["z"])
        print("%-34s N=%7d mu=%.4f+-%.4f sigma=%.3f gam=%.3f" % (
            lab, r["n_window"], r.get("mu", np.nan), r.get("mu_err", np.nan),
            r.get("sigma", np.nan), r.get("gamma", np.nan)))

    h = hist["minus"]
    fit(incl, "inclusive all")
    fit(h.sum(axis=(1, 2, 3)), "all eta, all phi (mu-)")
    for e in range(8):
        fit(h[:, e, :, :].sum(axis=(1, 2)), "eta8 %d [%.1f,%.1f) all phi" % (
            e, C.ETA8_EDGES[e], C.ETA8_EDGES[e + 1]))
    fit(C.slice_counts(h, {"category": "b", "role": "minus", "eta_idx": 3,
                           "phi_idx": 11, "pt_col": None}), "eta[1.2,2.4) phi bin 11")
    # peak-region shape comparison: per-bin vs 1/57 of inclusive
    b = C.slice_counts(h, {"category": "b", "role": "minus", "eta_idx": 3,
                           "phi_idx": 11, "pt_col": None})
    sel = (centers >= 88.0) & (centers <= 93.0)
    ratio = b[sel].sum() / incl[sel].sum()
    print("normalisation ratio per-bin/incl in 88-93:", round(float(ratio), 4))
    print("mean of per-bin window: %.4f   inclusive: %.4f" % (
        (b[sel] * centers[sel]).sum() / b[sel].sum(),
        (incl[sel] * centers[sel]).sum() / incl[sel].sum()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
