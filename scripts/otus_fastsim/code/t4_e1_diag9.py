# -*- coding: utf-8 -*-
"""Diagnostic 9: independent re-derivation of two phi-bin histograms from the MC file."""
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


def main():
    z = np.load(CACHE)
    hist = z["minus"]
    edges = af.REGIONS["z"]["m_edges"]
    # independent pass over the MC file
    nb = np.zeros((2, edges.size - 1), dtype=np.int64)
    with uproot.open(M.MC) as fh:
        for ch in fh[M.TREE].iterate(expressions=M.BRANCHES, step_size=2000000, library="ak"):
            d = M.select_z(ch)
            m = d["m"]
            if not m.size:
                continue
            eta = d["eta_m"]; phi = d["phi_m"]
            keep = (eta >= 1.2) & (eta < 2.4)
            ip = C.phi_index(phi)
            for k, want in enumerate((5, 11)):
                sel = keep & (ip == want)
                cnt, _ = np.histogram(m[sel], bins=edges)
                nb[k] += cnt.astype(np.int64)
    for k, want in enumerate((5, 11)):
        cached = C.slice_counts(hist, {"category": "b", "role": "minus", "eta_idx": 3,
                                       "phi_idx": want, "pt_col": None})
        print("phi %2d fresh N=%7d cached N=%7d  equal=%s" % (
            want, nb[k].sum(), cached.sum(), bool(np.array_equal(nb[k], cached))))
        y, x = np.histogram(0, bins=np.arange(86.0, 96.5, 0.5))
        a1, _ = np.histogram(np.repeat(x[:-1], 0.0), bins=np.arange(86.0, 96.5, 0.5))
        f, xx = None, None
        import t4_e1_fitfallback as FB
        y1, xx = FB.rebin(nb[k], edges, 86.0, 96.0, 0.5)
        y2, _ = FB.rebin(cached, edges, 86.0, 96.0, 0.5)
        print("  fresh ", " ".join("%5d" % v for v in y1))
        print("  cached", " ".join("%5d" % v for v in y2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
