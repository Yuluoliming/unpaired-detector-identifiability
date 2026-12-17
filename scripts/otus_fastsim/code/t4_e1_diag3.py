# -*- coding: utf-8 -*-
"""Diagnostic 3: print the per-bin MC histogram and residuals against scaled inclusive."""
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
    b = {"category": "b", "role": "minus", "eta_idx": 3, "phi_idx": 11, "pt_col": None}
    sl = C.slice_counts(hist["minus"], b)
    msk = (centers >= 87.0) & (centers <= 95.0)
    print("m      perbin   incl/96  ratio")
    for c, a, bb in zip(centers[msk], sl[msk], incl[msk]):
        print("%6.2f %8d %8.1f %7.2f" % (c, a, bb / 96.0, a / max(bb / 96.0, 1e-9)))
    for lab, counts, kind in (("perbin-gauss", sl, "gauss"), ("perbin-voigt", sl, "voigt"),
                              ("incl-voigt", incl, "voigt")):
        r = af.fit_hist(counts, af.REGIONS["z"], kind, tag=lab, pdg=af.PDG["z"])
        print("%-13s mu=%.4f+-%.4f sigma=%.3f gam=%.3f" % (
            lab, r.get("mu", np.nan), r.get("mu_err", np.nan), r.get("sigma", np.nan),
            r.get("gamma", np.nan)))
    # scaled-inclusive negative log likelihood comparison at two mu hypotheses
    return 0


if __name__ == "__main__":
    sys.exit(main())
