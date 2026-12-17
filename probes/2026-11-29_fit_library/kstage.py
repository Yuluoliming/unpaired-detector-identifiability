# -*- coding: utf-8 -*-
"""The data-stage configuration in one table: what the injection supplement has to reproduce.

For each resonance and cell: the data window count, the model window count from the adopted fit, the background
count from the same-sign template, the background share of the window, and the statistical error the data imposes
on the mean and on the unbiased variance.  Plus the adopted chi2 of each resonance.

Nothing here is a new measurement: every number is read from the layer cache and the two adopted fits.  It exists
because the supplement for the data-stage injection test has to state the sample sizes and the shares, and they
were only ever quoted scattered across notes.

usage: python -B kstage.py    (CPU; writes kstage.json)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.path.join(ROOT, "probes", "2026-11-29_background_layer"),
           os.path.join(ROOT, "task_book", "G3_payload"),
           os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"),
           os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")

FIT = {"Z": "data_fit_floor_Z.json", "J": "data_fit_floor_J_jpg2full.json"}


def main():
    os.environ["KF_J_MODEL"] = "ktheta_v5_J_jpg2full_full.json"
    import kfit as KF
    KF.MEAN_FLOOR["Z"] = KF.MEAN_FLOOR_MEASURED["Z"]
    KF.MEAN_FLOOR["J"] = KF.MEAN_FLOOR_MEASURED["J"]
    out = {}
    for res in ("Z", "J"):
        recs = KF.layer_arrays()[res]
        base, der, S = KF.model(res)
        data = KF.data_four(res)
        for c, r in zip(KF.CELLS[res], recs):
            data[c]["dc"] = r["dc"]
        N_m0 = {c: float(r["fit"]["N_m"]) for c, r in zip(KF.CELLS[res], recs)}
        blob = json.load(open(os.path.join(HERE, FIT[res]), encoding="utf-8"))
        par = np.array(blob["par"], float)
        theta, Lr, per = KF.unpack(par, res)
        fw, mean, var, chg, M = KF.model_moments(theta, res, base, der, S)
        rows = {}
        for k, c in enumerate(KF.CELLS[res]):
            rec = recs[k]
            N_m, N_c, k0, k1 = per[c]
            N_mw = fw[c] * N_m
            p = KF.L.predict(rec, N_mw, mean[c], var[c], chg[c], k0, k1, m_res=KF.MRES[res])
            n_tot = float(data[c]["n_tot"])
            B = float(p["B"])
            rows[str(c)] = {"data_window": n_tot, "model_window": N_mw, "background": B,
                            "bg_share": B / n_tot, "control_bins": int(rec["dc"].size),
                            "mean": float(data[c]["mom"][0]), "var": float(data[c]["mom"][1]),
                            "charge": float(data[c]["mom"][2]),
                            "sd_mean": float(np.sqrt(data[c]["mom"][1] / max(n_tot - 1.0, 1.0))),
                            "sd_var": float(data[c]["mom"][1] * np.sqrt(2.0 / max(n_tot - 1.0, 1.0))),
                            "sd_charge": float(np.sqrt(max(KF.L.predict(rec, N_mw, mean[c], var[c], chg[c],
                                                              k0, k1, m_res=KF.MRES[res]).get("qvar", 1e-12),
                                                        1e-12) / max(n_tot - 1.0, 1.0)))}
        tot = int(sum(r["data_window"] for r in rows.values()))
        print(res, "cells", len(rows), "window pairs", tot, "background",
              round(sum(r["background"] for r in rows.values()), 1), flush=True)
        for c, r in rows.items():
            print("  cell %-2s n %8.0f  model %8.0f  bg %7.0f  f %.3f  sd_mean %.4f MeV  sd_var %.4f"
                  % (c, r["data_window"], r["model_window"], r["background"], r["bg_share"],
                     1e3 * r["sd_mean"], 1e3 * r["sd_var"]), flush=True)
        out[res] = {"cells": rows, "window_pairs": tot, "chi2_sol": blob["chi2_sol"],
                    "ndf": blob["ndf"], "iters": blob["iters"], "fit": FIT[res],
                    "sigma_theta": blob["sigma_sol"][:12], "theta": blob["par"][:12]}
    json.dump(out, open(os.path.join(HERE, "kstage.json"), "w", encoding="utf-8"), indent=1)
    print("wrote kstage.json", flush=True)


if __name__ == "__main__":
    main()
