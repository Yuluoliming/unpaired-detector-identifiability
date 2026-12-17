# -*- coding: utf-8 -*-
"""The model's baseline window four numbers against the data's, cell by cell.

No fit, no floor: base is the kernel world at theta = 0 (kbackend_theta0.json), the data are the window's
unbiased moments from cache.npz.  The differences are what the window rows see at the starting point, in
MeV (mean) and per cent (variance, charge).

usage:  python -B kbase_vs_data.py [J Z]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kfit as K  # noqa: E402


def main():
    recs_all = K.layer_arrays()
    for res in sys.argv[1:] or ["J", "Z"]:
        recs = recs_all[res]
        base, der, S = K.model(res)
        data = K.data_four(res)
        N_m0 = {c: float(r["fit"]["N_m"]) for c, r in zip(K.CELLS[res], recs)}
        print("== %s: model at theta = 0 against the data's window moments" % res)
        print("  cell | n_model/N_m0 | mean model / data (GeV) | d mean (MeV) | var model / data (rel) "
              "| charge model / data")
        for c, r in zip(K.CELLS[res], recs):
            N_m = N_m0[c]
            nmod = base[c]["fw"] * N_m
            print("  %3d | %.4f | %.5f / %.5f | %+8.2f | %+8.4f | %+8.4f / %+8.4f"
                  % (c, nmod / N_m, base[c]["mean"], data[c]["mom"][0],
                     (base[c]["mean"] - data[c]["mom"][0]) * 1000.0,
                     base[c]["var"] / data[c]["mom"][1] - 1.0,
                     base[c]["charge"], data[c]["mom"][2]), flush=True)


if __name__ == "__main__":
    main()
