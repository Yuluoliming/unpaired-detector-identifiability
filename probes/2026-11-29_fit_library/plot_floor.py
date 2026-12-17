# -*- coding: utf-8 -*-
"""The model's window mean against the data, and what trusting it does to the twelve parameters.

Top row: per cell, the model's window mean at theta = 0 minus the data's, with the fit's quoted sigma for that
row (counting noise only).  The model side is the mixture the likelihood predicts (signal + k x template), so
the difference is the row's own residual; the ratio printed in each title is that difference over the quoted
width.  Bottom row: the twelve parameters in units of their prior, with and without the mean-row floor that
equals the largest measured mismatch (J/psi 2.67 MeV, Z 90.66 MeV).  Grey bands: the 0.316 and 0.949 lines that
separate "determined by the data", "partial" and "back to the prior".
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import kfit as K  # noqa: E402

FIG = os.path.join(ROOT, "figures", "2026-11-29_fit_library")
SHORT = ["a", "kappa", "c", "s", "d", "eps"] * 2


def main():
    os.makedirs(FIG, exist_ok=True)
    recs_all = K.layer_arrays()
    fig, ax = plt.subplots(2, 2, figsize=(13.5, 9.0))
    L = K.L
    for col, res in enumerate(("J", "Z")):
        recs = recs_all[res]
        base, der, S = K.model(res)
        data = K.data_four(res)
        d0 = json.load(open(os.path.join(HERE, "data_fit_%s.json" % res), encoding="utf-8"))
        Lh = K.whiteners(np.array(d0["par"], float), res, recs, data, base, der, S)
        cells, dm, sg = [], [], []
        for k, c in enumerate(zip(K.CELLS[res], recs)):
            pass
        for k, (c, r) in enumerate(zip(K.CELLS[res], recs)):
            N_m = float(r["fit"]["N_m"])
            p = L.predict(r, base[c]["fw"] * N_m, base[c]["mean"], base[c]["var"], base[c]["charge"],
                          float(r["fit"]["k0"]), float(r["fit"]["k1"]), m_res=K.MRES[res])
            cells.append(c)
            dm.append((p["mean"] - data[c]["mom"][0]) * 1000.0)
            sg.append(float(np.sqrt(np.sum(Lh[k][1, :] ** 2))) * 1000.0)
        ratio = min(abs(d) / s for d, s in zip(dm, sg)), max(abs(d) / s for d, s in zip(dm, sg))
        print(res, "dm", [round(d, 2) for d in dm], "sg", [round(s, 3) for s in sg],
              "ratio", round(ratio[0], 1), round(ratio[1], 1))
        x = np.arange(len(cells))
        a = ax[0, col]
        a.errorbar(x, dm, yerr=sg, fmt="o", color="C0", ms=6, capsize=3,
                   label="model mixture - data (theta = 0), error = the row's quoted sigma")
        floor = K.MEAN_FLOOR_MEASURED[res] * 1000.0
        a.axhline(0.0, color="0.3", lw=1)
        a.axhspan(-floor, floor, color="C1", alpha=0.18,
                  label="the floor adopted (%.2f MeV)" % floor)
        a.set_xticks(x)
        a.set_xticklabels([str(c) for c in cells])
        a.set_xlabel("cell")
        a.set_ylabel("window mean, model - data [MeV]")
        a.set_title("%s: the model's window mean is off by %.0f to %.0f times the row's width"
                    % ("J/psi" if res == "J" else "Z", ratio[0], ratio[1]), fontsize=10)
        a.grid(alpha=0.25)
        a.legend(fontsize=7, loc="best")
        # parameters
        b = json.load(open(os.path.join(HERE, "data_fit_floor_%s.json" % res), encoding="utf-8"))
        a2 = ax[1, col]
        xp = np.arange(12)
        for i in range(12):
            v0, s0 = d0["par"][i] / K.PRIOR[i], d0["sigma_sol"][i] / K.PRIOR[i]
            v1, s1 = b["par"][i] / K.PRIOR[i], b["sigma_sol"][i] / K.PRIOR[i]
            a2.errorbar(i - 0.14, v0, yerr=s0, fmt="o", color="C0", ms=5, capsize=3)
            a2.errorbar(i + 0.14, v1, yerr=s1, fmt="s", color="C1", ms=5, capsize=3)
        for y in (0.316, 0.949, -0.316, -0.949):
            a2.axhline(y, color="0.5", lw=1, ls="--")
        for y in (0.316, -0.316):
            a2.axhspan(-y, y, color="C2", alpha=0.10)
        a2.plot([], [], "o", color="C0", label="mean row as counting noise only")
        a2.plot([], [], "s", color="C1", label="mean row floored by the measured mismatch")
        a2.set_xticks(xp)
        a2.set_xticklabels(SHORT, fontsize=8)
        a2.set_ylabel("value in units of the prior")
        a2.set_title("%s: what survives (chi2/ndf %.2f -> %.2f)"
                     % ("J/psi" if res == "J" else "Z",
                        d0["chi2_sol"] / d0["ndf"], b["chi2_sol"] / b["ndf"]), fontsize=10)
        a2.set_ylim(-2.4, 7.2)
        a2.grid(alpha=0.25)
        a2.legend(fontsize=7, loc="best")
    fig.suptitle("The window mean row carries a model-side error, and it decides whether eps is a signal",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p = os.path.join(FIG, "mean_floor.png")
    fig.savefig(p, dpi=130)
    print("wrote", p)


if __name__ == "__main__":
    main()
