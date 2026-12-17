# -*- coding: utf-8 -*-
"""Diagnostic 8: print actual per-phi-bin histograms (cache) to see the shape difference."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t4_anchorfit as af  # noqa: E402
import t4_e1_common as C  # noqa: E402
import t4_e1_fitfallback as FB  # noqa: E402

CACHE = os.path.join(os.environ.get("TEMP", "."), "t4_e1_mc_hist.npz")


def main():
    z = np.load(CACHE)
    hist = z["minus"]
    edges = af.REGIONS["z"]["m_edges"]
    print("cache keys:", {k: z[k].shape for k in z.files})
    one = C.slice_counts(hist, {"category": "b", "role": "minus", "eta_idx": 3,
                               "phi_idx": 5, "pt_col": None})
    two = C.slice_counts(hist, {"category": "b", "role": "minus", "eta_idx": 3,
                               "phi_idx": 11, "pt_col": None})
    par = hist[:, 6:8, :, :].sum(axis=(1, 2, 3))
    print("shapes", one.shape, par.shape, "sums", one.sum(), two.sum(), par.sum())
    xe = np.arange(86.0, 96.5, 0.5)
    for lab, cnt in (("phi5", one), ("phi11", two), ("parent", par)):
        y, _ = FB.rebin(cnt, edges, 86.0, 96.0, 0.5)
        print(lab, " ".join("%6d" % v for v in y))
    # where does each phi bin's raw max sit?
    for ip in range(12):
        cnt = C.slice_counts(hist, {"category": "b", "role": "minus", "eta_idx": 3,
                                    "phi_idx": ip, "pt_col": None})
        y, x = FB.rebin(cnt, edges, 76.0, 106.0, 0.5)
        print("phi %2d argmax %.2f max %5d  counts90-92 %6d  total %7d" % (
            ip, x[int(np.argmax(y))], y.max(), y[(x >= 90) & (x <= 92)].sum(), cnt.sum()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
