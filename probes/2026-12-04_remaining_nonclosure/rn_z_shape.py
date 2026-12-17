# -*- coding: utf-8 -*-
"""Where is the width the Z rows ask for: in the core of the peak or in its wings?  (probe; GPU, one pass)

Label: probe; my implementation (Fable), no second implementation.  Sandbox numbers, not results.
Why: with kappa split by class (rn_kappa_split.py) the Z rows of the twelve-parameter fit ask, at |eta| < 1.2, for a
resolution stretch 0.10 above the J/psi's (6 errors).  The Z rows use the variance of the mass inside the frozen
window 81-101 GeV, of which the resolution makes about a tenth; the rest is the line shape.  A stretch widens the
core; a mismatch of the line shape or of the background sits in the wings.  The two are told apart by the binned
spectrum.

What is done
  model   one pass of the Z pool (the twelve-parameter engine with the direction term, weights A x T x U, same pool,
          seed and draws as the tables) at three parameter sets, with sums of (w, w x, w x^2), x = m - 91.1876, per
          cell and per 1 GeV bin from 60 to 120:
            zh  the fit with c = s = 0 (kbase4_Vzh.json)
            zk  the fit with kappa split by class (variant Z of rn_kappa_split.json), on the Z side: kappa_g0 + dZ0,
                kappa_g1 + dZ1, c = s = 0
            q   the baseline (kbase4.json, Vq: c_g0 = -5.0e-3 gives the width)
  data    the layer's cache (opposite-sign and same-sign sums per 1 GeV bin, the same x).
  fit     per cell and per model, over the 60 bins: opposite sign = N * (model share) + (k0 + k1 x) * same sign,
          three linear parameters, weights 1 / (opposite + k^2 same) iterated; no other freedom.
  read    (1) chi2 of that fit and where its pulls sit; (2) R(w) = variance of (data - background) inside
          [91 - w, 91 + w) over the model's, w = 2 .. 15 GeV, with errors from the counts; (3) data over model in
          rings of |m - 91|.

Known answer KZ1 (gates): the pass's bins 81 to 101 summed give the trusted engine's window sums (count, sum m,
sum m^2) at the same parameters to 1e-9 relative, per cell.
Predictions, written before the run (2026-12-04; probabilities mine).  Cell 4 is the pairs with mean |eta| < 0.6 and
mean pT above 40 GeV, where the Z variance row stood at +3.0 with c = s = 0.
  PZ1 (0.6)  model zh, cell 4: R rises with the window: R(10) - R(3) > 0.01, and R(3) is within 0.01 of 1.
  PZ2 (0.6)  model zk, cell 4: the core is overshot: R(3) < 0.99, while R(10) is within 0.005 of 1.
  PZ3 (0.5)  cell 4: the binned fit prefers zh to zk by more than 4 units of chi2.
  PZ4 (0.5)  model zh, summed over the five cells: data over model in the ring 6 to 10 GeV exceeds 1 by more than
             2 of its errors, and in the ring 0 to 2 GeV is within 2 errors of 1.
usage: TP_MODE=real python -B rn_z_shape.py -> rn_z_shape.json, rn_z_shape.npz
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TP = os.path.join(os.path.dirname(HERE), "2026-12-04_twelve_parameters_under_the_rule")
sys.path.insert(0, TP)
os.environ.setdefault("TP_MODE", "real")
import tp_build as B  # noqa: E402  (sets the paths of the engines)
import torch  # noqa: E402

MRES, NB, PER = 91.1876, 60, 48
RINGS = ((0, 2), (2, 4), (4, 6), (6, 10), (10, 15))
J = lambda p: json.load(open(p, encoding="utf-8"))


def thetas():
    vzh, vq, sp = J(os.path.join(TP, "kbase4_Vzh.json")), J(os.path.join(TP, "kbase4.json")), J(os.path.join(HERE, "rn_kappa_split.json"))["runs"]["Z"]
    zh = np.array(vzh["theta"], float)
    zh[[2, 3, 8, 9]] = 0.0
    zk = np.array(sp["theta"], float)
    zk[1] += sp["A"][0] * zk[2]
    zk[7] += sp["A"][1] * zk[8]
    zk[[2, 3, 8, 9]] = 0.0
    return {"zh": zh, "zk": zk, "q": np.array(vq["theta"], float)}


def model_pass(th):
    import zt_build_ref as ZB
    import tp_engine as TE
    import g3fit3_gpu as GG
    import kbackend as KB
    TT = TE.TT
    TT.install(GG)
    TT.STATE["on"] = True
    pool, W, nf = ZB.build_pool()
    spec = "ATU.none.all"
    trusted = ZB.E.run([(pool, W, ZB.SEED, None)], th, {k: [spec] for k in th})      # also sets the engine up
    s = KB.BL.SETUP["Z"]
    cells, nc, dev = list(s["cells"]), len(s["cells"]), GG.S["dev"]
    pars = {t: GG.G.par4(v) for t, v in th.items()}
    acc = {t: torch.zeros(nc * NB, 3, dtype=torch.float64, device=dev) for t in th}
    P = GG.pool_to_device(pool)
    m = GG.make_model("Z", P, np.arange(int(pool["n"]), dtype=np.int64), [int(v) for v in ZB.SEED], n_rep=1, weights=None)
    wt = torch.as_tensor(np.ascontiguousarray(W["ATU"]), device=dev)
    off = 0
    with torch.no_grad():
        for ch in m["chunks"]:
            n = int(ch["n"])
            w = wt[off:off + n]
            for t in th:
                b, mass, p1, p2 = GG.chunk_entries("Z", ch, pars[t])
                ok = (b >= 0) & (mass >= 60.0) & (mass < 120.0)
                row = torch.div(b, PER, rounding_mode="floor")
                ib = torch.clamp(torch.floor(mass - 60.0).long(), 0, NB - 1)
                flat = (row * NB + ib)[ok]
                x = (mass - MRES)[ok]
                ww = w[ok]
                a = acc[t]
                a[:, 0].index_add_(0, flat, ww)
                a[:, 1].index_add_(0, flat, ww * x)
                a[:, 2].index_add_(0, flat, ww * x * x)
            off += n
    GG.free(m)
    hist = {t: a.view(nc, NB, 3).cpu().numpy() for t, a in acc.items()}
    worst = 0.0
    for t in th:
        for i, c in enumerate(cells):
            h = hist[t][i, 21:41]
            n_w, s1, s2 = h[:, 0].sum(), h[:, 1].sum(), h[:, 2].sum()
            mine = (n_w, s1 + MRES * n_w, s2 + 2 * MRES * s1 + MRES * MRES * n_w, hist[t][i, :, 0].sum())
            tr = trusted[(t, spec)][int(c)]
            for a_, b_ in zip(mine, (tr["n_win"], tr["sum_m"], tr["sum_m2"], tr["n_tot"])):
                worst = max(worst, abs(a_ / b_ - 1.0))
    return cells, hist, worst


def bin_fit(d, ss, f, x):
    """opposite sign = N f + (k0 + k1 x) same sign; weights 1 / (d + k^2 ss), three iterations."""
    k = np.ones_like(d)
    for _ in range(4):
        wgt = 1.0 / np.maximum(d + k * k * ss, 1.0)
        A = np.stack([f, ss, x * ss], axis=1)
        p = np.linalg.solve(A.T @ (A * wgt[:, None]), A.T @ (wgt * d))
        k = p[1] + p[2] * x
    pull = (d - A @ p) * np.sqrt(wgt)
    return p, pull


def window_var(n, s1, s2):
    N = n.sum()
    mu = s1.sum() / N
    return N, mu, s2.sum() / N - mu * mu


def main():
    t0 = time.time()
    th = thetas()
    cells, hist, kz1 = model_pass(th)
    print("KZ1 largest relative difference to the trusted engine's window sums: %.2e  (%s)" % (kz1, "pass" if kz1 < 1e-9 else "FAIL"), flush=True)
    out = {"label": "probe; the Z spectrum per 1 GeV bin, data against three models", "thetas": {k: v.tolist() for k, v in th.items()},
           "KZ1": {"largest_relative_difference": kz1, "pass": bool(kz1 < 1e-9)}, "cells": {}, "wall_s": None}
    if kz1 >= 1e-9:
        json.dump(out, open(os.path.join(HERE, "rn_z_shape.json"), "w", encoding="utf-8"), indent=1)
        raise SystemExit("KNOWN ANSWER FAILED: stop.")
    cache = np.load(os.path.join(TP, "layer_all_cs0", "cache.npz"))
    osz, ssz = cache["os_Z"], cache["ss_Z"]
    cen = 60.5 + np.arange(NB)
    xn = (cen - MRES) / 30.0                                    # the layer's template coordinate (bg_layer.masks)
    ws = list(range(2, 16))
    keep = {}
    tot = {t: {r: np.zeros(3) for r in RINGS} for t in th}      # data signal, its variance, model
    for i, c in enumerate(cells):
        if int(c) == 19:
            continue
        d, d1, d2 = osz[i, 0], osz[i, 1], osz[i, 2]
        s, s1, s2 = ssz[i, 0], ssz[i, 1], ssz[i, 2]
        rec = {}
        for t in th:
            h = hist[t][i]
            f = h[:, 0] / h[:, 0].sum()
            p, pull = bin_fit(d, s, f, xn)
            k = p[1] + p[2] * xn
            sig, sig1, sig2 = d - k * s, d1 - k * s1, d2 - k * s2            # data minus background, per bin
            vard = d + k * k * s
            R, eR = [], []
            for w in ws:
                sl = slice(31 - w, 31 + w)                                     # [91 - w, 91 + w)
                N, mu, v = window_var(sig[sl], sig1[sl], sig2[sl])
                Nm, mum, vm = window_var(h[sl, 0], h[sl, 1], h[sl, 2])
                nb = np.maximum(d[sl], 1.0)                                   # per-bin mean and mean square of x from the opposite-sign sums
                xb, x2b = d1[sl] / nb, d2[sl] / nb
                dv = (x2b - 2 * mu * xb + mu * mu - v) / N                    # d var / d count of bin b
                ev = np.sqrt(np.sum(vard[sl] * dv * dv))
                R.append(v / vm)
                eR.append(ev / vm)
            rings = {}
            for lo, hi in RINGS:
                mk = (np.abs(cen - 91.0) >= lo) & (np.abs(cen - 91.0) < hi)
                ds, dm, e2 = sig[mk].sum(), p[0] * f[mk].sum(), vard[mk].sum()
                rings["%d-%d" % (lo, hi)] = [float(ds / dm), float(np.sqrt(e2) / dm)]
                tot[t][(lo, hi)] += np.array([ds, e2, dm])
            rec[t] = {"N": float(p[0]), "k0": float(p[1]), "k1": float(p[2]), "chi2": float(pull @ pull), "nbin": NB, "npar": 3,
                      "chi2_window_bins": float(pull[21:41] @ pull[21:41]), "R": [float(v) for v in R], "eR": [float(v) for v in eR], "rings": rings,
                      "background_share_in_window": float((k * s)[21:41].sum() / d[21:41].sum())}
            keep["pull_%s_%d" % (t, c)] = pull
            keep["sig_%s_%d" % (t, c)] = sig
            keep["model_%s_%d" % (t, c)] = p[0] * f
        out["cells"][str(c)] = rec
        print("cell %2d" % c + "".join("  %s: chi2 %6.1f (window bins %5.1f)  R(3) %.4f R(5) %.4f R(10) %.4f +-%.4f  B %.3f"
                                        % (t, rec[t]["chi2"], rec[t]["chi2_window_bins"], rec[t]["R"][1], rec[t]["R"][3], rec[t]["R"][8], rec[t]["eR"][8],
                                           rec[t]["background_share_in_window"]) for t in th), flush=True)
    out["rings_all_cells"] = {t: {"%d-%d" % r: [float(v[0] / v[2]), float(np.sqrt(v[1]) / v[2])] for r, v in tot[t].items()} for t in th}
    for t in th:
        print("rings, five cells, %s: " % t + "  ".join("%s %.4f+-%.4f" % (k, v[0], v[1]) for k, v in out["rings_all_cells"][t].items()), flush=True)
    c4 = out["cells"]["4"]
    rz, rk = c4["zh"]["R"], c4["zk"]["R"]
    ra = out["rings_all_cells"]["zh"]
    out["windows_GeV"] = ws
    out["PZ1"] = {"R3": rz[1], "R10": rz[8], "hit": bool(rz[8] - rz[1] > 0.01 and abs(rz[1] - 1) < 0.01)}
    out["PZ2"] = {"R3": rk[1], "R10": rk[8], "hit": bool(rk[1] < 0.99 and abs(rk[8] - 1) < 0.005)}
    out["PZ3"] = {"chi2_zh": c4["zh"]["chi2"], "chi2_zk": c4["zk"]["chi2"], "hit": bool(c4["zk"]["chi2"] - c4["zh"]["chi2"] > 4)}
    out["PZ4"] = {"ring_6_10": ra["6-10"], "ring_0_2": ra["0-2"],
                  "hit": bool((ra["6-10"][0] - 1) > 2 * ra["6-10"][1] and abs(ra["0-2"][0] - 1) < 2 * ra["0-2"][1])}
    out["wall_s"] = time.time() - t0
    for k in ("PZ1", "PZ2", "PZ3", "PZ4"):
        print(k, json.dumps(out[k]))
    np.savez(os.path.join(HERE, "rn_z_shape.npz"), centres=cen, cells=np.array([c for c in cells if int(c) != 19]),
             **{"hist_%s" % t: hist[t] for t in th}, **keep)
    json.dump(out, open(os.path.join(HERE, "rn_z_shape.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
