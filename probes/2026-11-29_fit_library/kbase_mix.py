# -*- coding: utf-8 -*-
"""The theta = 0 offset the window mean row actually sees: the model's mixture, not its signal alone.

kbase_vs_data.py compared the model's signal mean with the data's window mean, which also holds the
background; the background's mean is not the signal's, so that difference is not the row's residual.  Here the
model side is the same mixture the likelihood predicts (bg_like.predict: signal + k x same-sign template), and
the background's share of the difference is printed separately.

usage:  python -B kbase_mix.py [J Z]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kfit as K  # noqa: E402

L = K.L


def main():
    recs_all = K.layer_arrays()
    for res in sys.argv[1:] or ["J", "Z"]:
        recs = recs_all[res]
        base, der, S = K.model(res)
        data = K.data_four(res)
        print("== %s" % res, flush=True)
        print("  cell | mix - data (MeV) | row sigma (MeV) | bg share (MeV) | signal-only - data | dvar mix/data"
              " | B/n", flush=True)
        worst = 0.0
        for c, r in zip(K.CELLS[res], recs):
            fit = r["fit"]
            N_m, N_c = float(fit["N_m"]), float(fit["N_c"])
            k0, k1 = float(fit["k0"]), float(fit["k1"])
            N_mw = base[c]["fw"] * N_m
            p = L.predict(r, N_mw, base[c]["mean"], base[c]["var"], base[c]["charge"], k0, k1,
                          m_res=K.MRES[res])
            B, M1, M2, Qb, ws = L._background_aggregates(r, k0, k1, K.MRES[res])
            bm = M1 / B if B > 0 else float("nan")
            n = p["n"]
            share = B / n * (bm - p["mean"]) if n > 0 else float("nan")
            dm = (p["mean"] - data[c]["mom"][0]) * 1000.0
            do = (base[c]["mean"] - data[c]["mom"][0]) * 1000.0
            C4 = np.array(L.window_cov(r, N_mw, base[c]["mean"], base[c]["var"], base[c]["charge"], k0, k1,
                                       m_res=K.MRES[res], q2_m=K.Q2), float)
            sig = np.sqrt(max(C4[1, 1], 0.0)) * 1000.0
            print("  %3d | %+9.2f | %8.2f | %+9.2f | %+9.2f | %+8.4f | %.4f"
                  % (c, dm, sig, share * 1000.0, do, p["var"] / data[c]["mom"][1] - 1.0, B / n), flush=True)
            worst = max(worst, abs(dm))
        print("  worst |mix - data| = %.2f MeV" % worst, flush=True)


if __name__ == "__main__":
    main()
