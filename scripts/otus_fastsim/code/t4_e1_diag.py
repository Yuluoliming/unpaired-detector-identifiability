# -*- coding: utf-8 -*-
"""Diagnostic: is the per-bin peak shift fit noise or fitter instability?

Thins the inclusive MC Z histogram (built exactly as in t4_e1_mc.py) to the per-bin
statistics (~7e4 pairs in the fit window) and refits the same anchor model many times.
Prints the scatter of mu and compares it with the quoted curve_fit error.
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t4_anchorfit as af  # noqa: E402
import t4_e1_common as C  # noqa: E402
import t4_e1_mc as M  # noqa: E402


def main(n_rep=20, seed=7):
    rng = np.random.default_rng(seed)
    t0 = time.time()
    edges = af.REGIONS["z"]["m_edges"]
    centers = 0.5 * (edges[:-1] + edges[1:])
    hist = np.zeros(edges.size - 1, dtype=np.int64)
    with __import__("uproot").open(M.MC) as fh:
        for ch in fh[M.TREE].iterate(expressions=M.BRANCHES, step_size=1000000, library="ak"):
            d = M.select_z(ch)
            m = d["m"]
            im = np.searchsorted(edges, m, side="right") - 1
            ok = (im >= 0) & (im < hist.size)
            hist += np.bincount(im[ok], minlength=hist.size)
    print("inclusive MC hist inside 76-106:", hist[(centers >= 76) & (centers <= 106)].sum(),
          " (%.1fs)" % (time.time() - t0))
    mus, errs, sigs = [], [], []
    for rep in range(n_rep):
        thin = rng.binomial(hist, 7.0e4 / max(hist.sum(), 1))
        r = af.fit_hist(thin, af.REGIONS["z"], "voigt", tag="thin%d" % rep, pdg=af.PDG["z"])
        if r.get("mu"):
            mus.append(r["mu"]); errs.append(r["mu_err"]); sigs.append(r["sigma"])
    mus, errs, sigs = map(np.array, (mus, errs, sigs))
    print("thinned n_rep=%d  mu mean %.4f  std %.4f  (quoted err median %.4f)" % (
        mus.size, mus.mean(), mus.std(), np.median(errs)))
    print("mu range %.3f - %.3f ; sigma std %.3f" % (mus.min(), mus.max(), sigs.std()))
    print("values:", np.round(mus, 3))
    return 0


if __name__ == "__main__":
    sys.exit(main())
