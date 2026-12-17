"""The model's own window mean in the narrow core, against the data's.

The data's peak position moves by only 0.15 MeV from ipt 2 to ipt 3 (kcore.py), while the model's wide-window
mean moves by 3.58 MeV at the fit solution.  If the model's core moves too, its peak position depends on pT
and the misfit is a scale; if it is flat, the wide-window difference is the model's low-mass tail.

Run before looking (2026-11-29): P1 the model's core ipt 3 minus ipt 2 split is below 1 MeV (0.6);
P2 the model's core mean is within 1 MeV of the data's core mean in every cell (0.5);
P3 the wide-window run at the same theta reproduces the fit's model means (3.0889 to 3.0944 GeV) to 0.1 MeV (0.8).
"""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "probes", "2026-11-29_background_layer"),
                os.path.join(ROOT, "task_book", "G3_payload"),
                os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src")]
import kfit as KF
import kbackend as KB
import kv5 as KV
import bg_layer as BL

MRES = KF.MRES["J"]
POOL_NPZ = os.path.join(os.path.dirname(KV.CACHE), "jpg2_pool_250_half.npz")
STRIDE = int(os.environ.get("KC_STRIDE", "8"))
KEYS = ("q", "pt", "gpt", "eta", "phi")

def load_pool():
    z = np.load(POOL_NPZ)
    j = {"n": int(z["n"][0])}
    for k in KEYS:
        j[k] = z[k]
    return j, z["w"].astype(np.float64)

def moments(theta, j, w, win):
    BL.SETUP["J"]["win"] = win
    sums, meta = KB.model_cell_sums("J", None, j, None, theta, 1, STRIDE, w_override=w)
    return KB.moments(sums, "J")

def main():
    j, w = load_pool()
    sol = json.load(open(os.path.join(HERE, "data_fit_floor_J_v5.json"), encoding="utf-8"))
    theta = np.array(sol["par"][:12], float)
    kc = json.load(open(os.path.join(HERE, "kcore.json"), encoding="utf-8"))
    cells = KF.CELLS["J"]
    wide = moments(theta, j, w, (2.95, 3.25))
    core = moments(theta, j, w, (MRES - 0.04, MRES + 0.04))
    out = {"stride": STRIDE, "theta": theta.tolist(), "cells": {}}
    ipt = np.array([(c - 1) % 5 + 1 for c in cells])
    print("cell ipt  model_wide  model_core  data_core  core-wide_model  model_data_core")
    mw, mc, dc = [], [], []
    for k, c in enumerate(cells):
        e = {"ipt": int(ipt[k]), "model_wide": wide[c]["mean"], "model_core": core[c]["mean"],
             "data_core": kc["cells"][k]["core40"]["mean_bg_sub"],
             "data_wide": kc["cells"][k]["wide_mean"]}
        e["core_minus_wide_model_MeV"] = 1e3 * (e["model_core"] - e["model_wide"])
        e["model_minus_data_core_MeV"] = 1e3 * (e["model_core"] - e["data_core"])
        mw.append(e["model_wide"]); mc.append(e["model_core"]); dc.append(e["data_core"])
        out["cells"][str(c)] = e
        print("%3d  %d  %.5f  %.5f  %.5f  %+7.2f  %+7.2f"
              % (c, ipt[k], e["model_wide"], e["model_core"], e["data_core"],
                 e["core_minus_wide_model_MeV"], e["model_minus_data_core_MeV"]))
    mw, mc, dc = map(np.array, (mw, mc, dc))
    out["splits"] = {"model_wide_ipt3_minus_ipt2_MeV": 1e3 * (mw[ipt == 3].mean() - mw[ipt == 2].mean()),
                     "model_core_ipt3_minus_ipt2_MeV": 1e3 * (mc[ipt == 3].mean() - mc[ipt == 2].mean()),
                     "data_core_ipt3_minus_ipt2_MeV": 1e3 * (dc[ipt == 3].mean() - dc[ipt == 2].mean())}
    out["predictions"] = {
        "P1": bool(abs(out["splits"]["model_core_ipt3_minus_ipt2_MeV"]) < 1.0),
        "P2": bool(np.all(np.abs(mc - dc) < 1e-3)),
        "P3": bool(np.all(np.abs(mw - np.array([kc["cells"][k]["wide_mean"] for k in range(len(cells))])) < 0.02))}
    print("split ipt3-ipt2: model wide %+0.3f  model core %+0.3f  data core %+0.3f MeV"
          % (out["splits"]["model_wide_ipt3_minus_ipt2_MeV"], out["splits"]["model_core_ipt3_minus_ipt2_MeV"],
             out["splits"]["data_core_ipt3_minus_ipt2_MeV"]))
    print("P1", out["predictions"]["P1"], "P2", out["predictions"]["P2"], "P3", out["predictions"]["P3"])
    json.dump(out, open(os.path.join(HERE, "kcore2.json"), "w"), indent=1)
    print("wrote kcore2.json")

if __name__ == "__main__":
    main()