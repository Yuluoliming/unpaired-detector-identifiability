# -*- coding: utf-8 -*-
"""The model side of the data-stage fit: per cell, the model's window count and its three moments at theta.

Same pipeline as bg_layer.model_share (g3fit3_gpu.make_model -> chunk_entries), extended to accumulate, per cell
and per mass bin, the count, sum(m), sum(m^2), sum(qv), sum(qv^2) inside the window and the count over the whole
range.  theta is fsh2's twelve numbers (G.par4); theta = 0 is the layer with no correction.

Known answer, written before the run: at theta = 0 the window fractions must equal the layer's (fcons_z.json /
jpsi_weights_v5_layerb.json) to 1e-9 relative, because the pool, the weights and the seed are the same.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (os.path.join(ROOT, "probes", "2026-11-29_background_layer"),
           os.path.join(ROOT, "task_book", "G3_payload"),
           os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"),
           os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")

import bg_layer as BL

SEED = 20261129
ALL_J = BL.ALL_J
MRES = BL.MRES


def cells_of(res):
    return BL.SETUP[res]["cells"] if res == "Z" else ALL_J


def model_cell_sums(res, pool_z, pool_j, w_j, theta=None, n_rep=1, stride=1, seed=SEED, idx=None,
                     w_override=None):
    """Per cell: the model's count in the window, sum(m), sum(m^2), sum(qv), sum(qv^2), and the count over the
    whole range.  Returns (dict cell -> dict, meta)."""
    import torch
    import g3fit3_gpu as GG
    s = BL.SETUP[res]
    all_cells = cells_of(res)
    nb = s["edges"].size - 1
    per = 48 if res == "Z" else 12
    pool = pool_z if res == "Z" else pool_j
    weights = None if res == "Z" else w_j
    if w_override is not None:
        weights = w_override
    GG.setup()
    P = GG.pool_to_device(pool)
    if idx is None:
        idx = np.arange(0, pool["n"], int(stride))
    idx = np.asarray(idx, dtype=np.int64)
    wts = None if weights is None else np.asarray(weights, dtype=np.float64)[idx]
    m = GG.make_model(res, P, idx, [seed], n_rep=int(n_rep), weights=wts)
    par = GG.G.par4(theta)
    dev = GG.S["dev"]
    e = torch.as_tensor(s["edges"], device=dev)
    win = torch.as_tensor(np.array([s["win"][0], s["win"][1]]), device=dev)
    ncell = len(all_cells)
    acc = torch.zeros(ncell, 6, dtype=torch.float64, device=dev)   # n_tot, n_win, sum m, sum m2, sum qv, sum qv2
    with torch.no_grad():
        for ch in m["chunks"]:
            b, mass, p1, p2 = GG.chunk_entries(res, ch, par)
            ok = (b >= 0) & (mass >= float(s["edges"][0])) & (mass < float(s["edges"][-1]))
            row = torch.div(b, per, rounding_mode="floor")
            inwin = ok & (mass >= win[0]) & (mass < win[1])
            qv = torch.where(ch["pos1"], 1.0 / p1 - 1.0 / p2, 1.0 / p2 - 1.0 / p1)
            w = torch.ones_like(mass) if ch["w"] is None else ch["w"]
            w = torch.where(ok, w, torch.zeros_like(w))
            ww = torch.where(inwin, w, torch.zeros_like(w))
            cols = torch.stack([torch.where(ok, w, torch.zeros_like(w)), ww, ww * mass, ww * mass * mass,
                                ww * qv, ww * qv * qv], dim=1)
            flat = row * 6
            for j in range(6):
                acc[:, j].index_add_(0, row[ok], cols[ok, j])
    GG.free(m)
    a = acc.cpu().numpy()
    out = {}
    for j, c in enumerate(all_cells):
        out[int(c)] = {"n_tot": float(a[j, 0]), "n_win": float(a[j, 1]), "sum_m": float(a[j, 2]),
                       "sum_m2": float(a[j, 3]), "sum_q": float(a[j, 4]), "sum_q2": float(a[j, 5])}
    return out, {"cells": [int(c) for c in all_cells], "n_pairs_used": int(idx.size), "n_rep": int(n_rep)}


def moments(sums, res):
    """Window fractions and the three moments, per cell (the ones the fit's prediction needs)."""
    out = {}
    for c, d in sums.items():
        n, mt = d["n_win"], d["n_tot"]
        if n <= 0:
            out[c] = {"fw": 0.0, "n": 0.0, "mean": np.nan, "var": np.nan, "charge": np.nan}
            continue
        mean = d["sum_m"] / n
        var = d["sum_m2"] / n - mean * mean
        out[c] = {"fw": n / mt, "n": n, "mean": mean, "var": var, "charge": d["sum_q"] / n,
                  "q2": d["sum_q2"] / n}
    return out


def main():
    stride = int(os.environ.get("KB_STRIDE", "1"))
    theta = None
    z, j, wj = BL.pools()
    ref = json.load(open(os.path.join(ROOT, "probes", "2026-11-29_bg_weight_loop", "fcons_z.json")))
    out = {"stride": stride, "n_rep": 1, "cells": {}}
    for res in ("Z", "J"):
        sums, meta = model_cell_sums(res, z, j, wj, theta, 1, stride)
        mo = moments(sums, res)
        out["cells"][res] = {"moments": {str(k): {kk: (None if not np.isfinite(vv) else float(vv))
                                                  for kk, vv in v.items()} for k, v in mo.items()}, "meta": meta}
        print(res, json.dumps({str(k): {kk: (None if not np.isfinite(vv) else round(float(vv), 6))
                                        for kk, vv in v.items()} for k, v in mo.items()}))
    base = ref.get("baseline", {}).get("window_share")
    if base:
        got = [out["cells"]["Z"]["moments"][str(c)]["fw"] for c in (4, 8, 9, 13, 14, 19)]
        rel = [abs(g - b) / abs(b) for g, b in zip(got, base)]
        print("Z window-share known answer: max relative difference %.3e" % max(rel))
        out["known_answer_window_share_max_rel"] = float(max(rel))
    out_name = os.environ.get("KB_OUT", "kbackend_smoke.json")
    json.dump(out, open(os.path.join(HERE, out_name), "w"), indent=1)
    print("written " + out_name)


if __name__ == "__main__":
    main()
