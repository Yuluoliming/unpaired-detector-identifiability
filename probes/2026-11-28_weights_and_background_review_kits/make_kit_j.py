# -*- coding: utf-8 -*-
"""Kit of the J/psi weight, fourth version (REV19, REV20): inputs and reference answers.

Inputs written to D:/otus_program_data/weights_background_review_kit/j/ :
   model_rows.npz      nine columns of the cached model rows (100 gun files), float32 as cached
   data_rows.npz       the data rows of P2.load_data with `region` (+1 window, -1 sideband) instead of a weight
   c_per_cell.json     the eight numbers of jpsi_weights_v4.py's data step (from jpsi_weight_recipe_v4.npz)
The reference answers are computed HERE from these files with the functions of jpsi_weights_v4.py, and must
equal jpsi_weight_recipe_v4.npz (same code, same inputs; no random numbers).  Not covered by this kit: reading
the gun files, the kinematics and the selection of the data pairs, and how c is obtained.

usage: python -B make_kit_j.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = "D:/otus_program_data/weights_background_review_kit/j"
sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights"))
MODEL_KEYS = ("mass", "pt_pre", "absy_pre", "mu_lo", "mu_hi", "pt", "absy", "dphi", "abs_eta_hi")
DATA_KEYS = ("mu_lo", "mu_hi", "pt", "absy", "dphi", "abs_eta_hi")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import jpsi_weights_v4 as V4
    os.makedirs(OUT, exist_ok=True)
    rec = np.load(os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights", "jpsi_weight_recipe_v4.npz"))
    with np.load(os.path.join(V4.W1.CACHE, "model_hi_000_100.npz")) as z:
        np.savez(os.path.join(OUT, "model_rows.npz"), **{k: z[k] for k in MODEL_KEYS})
    D = V4.P2.load_data()
    np.savez(os.path.join(OUT, "data_rows.npz"), cell=D["cell"].astype(np.int64), region=np.where(D["w"] > 0, 1, -1).astype(np.int64), **{k: D[k].astype(np.float64) for k in DATA_KEYS})
    with open(os.path.join(OUT, "c_per_cell.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"cells": [int(c) for c in rec["cells"]], "c": [repr(float(v)) for v in rec["c_per_cell"]]}, f, indent=1)
    del D

    # the reference, from the exported files only
    with np.load(os.path.join(OUT, "model_rows.npz")) as z:
        M = {k: z[k].astype(np.float64) for k in z.files}
    with np.load(os.path.join(OUT, "data_rows.npz")) as z:
        DD = {k: z[k] for k in z.files}
    with open(os.path.join(OUT, "c_per_cell.json"), encoding="utf-8") as f:
        cj = json.load(f)
    c_cell = np.full(20, 0.75)
    for c, v in zip(cj["cells"], cj["c"]):
        c_cell[c] = float(v)
    DD["w"] = np.where(DD["region"] > 0, 1.0, -c_cell[DD["cell"]])
    b = (M["pt_pre"] / 30.0) ** 4
    # chain4, kept open here to store w0
    S5, W1, W2 = V4.S5, V4.W1, V4.W2
    Y = V4.Y7
    agg_all = S5.aggregate(M, b, Y)
    kc = (S5.E_LO[agg_all["ilo"]] >= 8.5 - 1e-9) & (S5.E_HI[agg_all["ihi"]] >= 13.5 - 1e-9)
    r = S5.fit({k: v[kc] for k, v in agg_all.items()}, S5.data_hists(DD, (DD["mu_lo"] >= 8.5) & (DD["mu_hi"] >= 13.5), Y), 14.0, 20.0, Y)
    m8 = W1.above(M)
    w0 = np.zeros(M["mass"].size)
    w0[m8] = S5.row_weights(W1.sub(M, m8), b[m8], r)
    yc = V4.nodes(M, w0, Y)
    w0[m8] = V4.s_rows(W1.sub(M, m8), b[m8], r, yc)
    w, t1, t2, rounds, move, lost = W2.rake(DD, M, w0, True, rounds=V4.ROUNDS)
    n1 = [len(e) - 1 for _, e in V4.F.S3]
    ref = {"par": r["par"], "e1": r["e1"], "e2": r["e2"], "fit_passes": np.array(float(r["iterations"])), "yc": yc, "T1": t1.reshape(n1),
           "T2": t2.reshape(len(W2.E_D) - 1, len(W2.E_H) - 1), "rake_rounds": np.array(float(rounds)), "w0_sum": np.array(w0.sum()), "w_first": w[:V4.N_FIRST], "w_sum": np.array(w.sum())}
    np.savez(os.path.join(HERE, "reference_j.npz"), **ref)
    d = {"par": float(np.max(np.abs(r["par"] - rec["par"]))), "T1": float(np.max(np.abs(t1 - rec["T1"]))), "T2": float(np.max(np.abs(t2 - rec["T2"]))),
         "yc": float(np.max(np.abs(yc - rec["y_nodes"]))), "w_first": float(np.max(np.abs(w[:V4.N_FIRST] - rec["check_weights_first_rows"])))}
    print("J/psi weight: %d rows, %d data rows ; fit passes %d, rake rounds %d, last move %.1e ; reference arrays %d" % (M["mass"].size, DD["w"].size, r["iterations"], rounds, move, len(ref)))
    print("   against jpsi_weight_recipe_v4.npz, largest differences: " + " ; ".join("%s %.1e" % kv for kv in d.items()))
    print("   shapes: " + " ; ".join("%s %s" % (k, np.shape(v)) for k, v in ref.items()))


if __name__ == "__main__":
    main()
