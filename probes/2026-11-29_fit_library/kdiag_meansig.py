# -*- coding: utf-8 -*-
"""How big are the per-cell window-mean offsets the fit asks for, in MeV?

Rebuilds the 4x4 window covariance the twelve-parameter fit used at its solution (frozen whitening)
and prints, per cell, the sigma of the mean row and the offset a pull of that size corresponds to.
The point of the number is the comparison with jpsi_wt_sens.py: a hundred-per-cent reweighting of the
model pool moves the per-cell window mean by at most 1.42 MeV, so an offset much above that cannot be
the weight's fault.

usage:  python -B kdiag_meansig.py J Z
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kfit as K  # noqa: E402


def main():
    recs_all = K.layer_arrays()
    for res in sys.argv[1:]:
        recs = recs_all[res]
        base, der, S = K.model(res)
        data = K.data_four(res)
        for c, r in zip(K.CELLS[res], recs):
            data[c]["dc"] = r["dc"]
        d = json.load(open(os.path.join(HERE, "data_fit_%s.json" % res), encoding="utf-8"))
        b = json.load(open(os.path.join(HERE, "data_fit_blocks_%s.json" % res), encoding="utf-8"))
        par = np.array(d["par"], float)
        Lh = K.whiteners(par, res, recs, data, base, der, S)
        print("== %s: sigma of the mean row and the offset its pull implies" % res)
        worst = 0.0
        for k, c in enumerate(K.CELLS[res]):
            Lc = Lh[k]
            s_mean = float(np.sqrt(np.sum(Lc[1, :] ** 2)))
            pull = b["cells"][str(c)]["pulls"][1]
            off = pull * s_mean * 1000.0
            worst = max(worst, abs(off))
            print("  cell %-2s  sigma_mean %.3f MeV  pull %+5.2f  ->  offset %+6.2f MeV"
                  % (c, s_mean * 1000.0, pull, off))
        print("  worst |offset| %.2f MeV   (reweighting bound 1.42 MeV)" % worst)


if __name__ == "__main__":
    main()
