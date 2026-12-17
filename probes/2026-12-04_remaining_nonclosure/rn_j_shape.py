# -*- coding: utf-8 -*-
"""The J/psi peak per 10 MeV bin, data under the rule against the model: core or wings?  (probe; GPU, two passes)

Label: probe; my implementation (Fable), no second implementation.  Sandbox numbers, not results.
Why: on the Z (rn_z_shape.py) the data have a narrower core and heavier wings than the uniformly stretched model, and
the window variance reads the wings as resolution.  On 2026-12-03 the same was seen on the J/psi with the old
selection (probes/2026-12-03_jpsi_window_background).  Here it is looked at under the rule of 2026-12-03 (phi moved
to the decay point, pairs that cannot be moved dropped) with the model side of the rule (pass probability, the
signed opening angle in the data's proportion, the direction term), i.e. the model of the twelve-parameter fit.

What is done
  model   the J/psi pool of the tables (same files, seed and draws; weight W1, step cut after the kernel, pass
          probability, opening-angle table, direction term) at the parameter sets named below, with sums of
          (w, w x, w x^2), x = m - 3.0969, per cell and per 10 MeV bin of 2.60 to 3.55 (the layer's bins).
            zh  the fit with c = s = 0 (kbase4_Vzh.json)
            n   the same with kappa_g0 = 0.078 and kappa_g1 = 0.118 (the network route's values in the 2 sigma_68
                window, 2026-12-04): a narrower kernel
            w   the same with kappa_g0 = 0.135 and kappa_g1 = 0.145 (kbase3's values, before the rule): a wider one
  data    the layer's cache (layer_all_cs0: opposite-sign and same-sign sums per bin, the same x).
  fit     per cell and per model, over the 80 bins of 2.70 to 3.50: opposite sign = N * (model share) +
          (k0 + k1 x) * same sign; three linear parameters, weights 1 / (opposite + k^2 same) iterated.
  read    (1) chi2 of that fit; (2) data minus background over the model in regions of the mass; (3) R(w) =
          variance of (data - background) inside [3.10 - w, 3.10 + w) over the model's, both from the per-bin sums.

Known answer KJ1 (gates): my pass's bins 2.95 to 3.25 summed give the trusted engine's window sums (weight,
weight x mass, weight x mass^2; spec W1.after.all of tp_engine.run) at the same parameters to 1e-9 relative, per cell.
Predictions, written before the run (2026-12-04; probabilities mine).  Cells 2, 3, 7, 8 are the pairs with mean
|eta| < 1.2 (pT 8-15 and 15-40 GeV).
  PJ1 (0.6)  model zh: the binned chi2 (80 bins, 3 parameters) is above 160 in at least three of cells 2, 3, 7, 8.
  PJ2 (0.6)  the narrower model n has a lower binned chi2 than zh in at least three of cells 2, 3, 7, 8.
  PJ3 (0.6)  model zh, the eight cells summed: data over model is above 1 by more than 2 of its errors in the peak
             region 3.08-3.12 and below 1 by more than 2 errors in the two shoulders 3.05-3.08 and 3.12-3.15 taken
             together.
  PJ4 (0.5)  model zh, cell 2: R rises with the window, R(0.15) - R(0.05) > 0.02.
  PJ5 (0.6)  the wider model w has a higher binned chi2 than zh in all four of cells 2, 3, 7, 8.
usage: TP_MODE=real python -B rn_j_shape.py -> rn_j_shape.json, rn_j_shape.npz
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

M0 = 3.0969
CELLS = (2, 3, 7, 8, 12, 13, 17, 18)
REGIONS = ((2.70, 2.90), (2.90, 2.95), (2.95, 3.00), (3.00, 3.05), (3.05, 3.08), (3.08, 3.12), (3.12, 3.15), (3.15, 3.20), (3.20, 3.25),
           (3.25, 3.30), (3.30, 3.50))
WS = (0.03, 0.05, 0.07, 0.10, 0.15)
J = lambda p: json.load(open(p, encoding="utf-8"))
tl = lambda m: print("[%s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def thetas():
    zh = np.array(J(os.path.join(TP, "kbase4_Vzh.json"))["theta"], float)
    zh[[2, 3, 8, 9]] = 0.0
    n, w = zh.copy(), zh.copy()
    n[1], n[7] = 0.078, 0.118
    w[1], w[7] = 0.135, 0.145
    return {"zh": zh, "n": n, "w": w}


def setup():
    import jtc_build_ref as JB
    import tp_engine as TE
    table = J(os.path.join(TP, "tables_J_mix_cs0", "tp_build.json"))["table"]
    dt = B.j_options(TE, "mix", table)
    C = JB.C
    rec5 = np.load(C.REC5)
    rec5 = {k: rec5[k] for k in rec5.files}
    files, hi, lo = JB.file_list(200, 50)
    mult = JB.mult_for(hi, lo)
    blocks = lambda: TE.blocks_from_files(files, rec5, (7.0, 12.0), 5_000_000, mult, 20261204)
    return TE, blocks, table


def my_pass(TE, blocks, th):
    """The loop of tp_engine.run for the one spec W1.after.all, with (w, w x, w x^2) per cell and bin."""
    import g3fit3_gpu as GG
    import kbackend as KB
    TT = TE.TT
    s = KB.BL.SETUP["J"]
    cells = list(KB.BL.ALL_J)
    nc, per = len(cells), 12
    dev = GG.S["dev"]
    edges = torch.as_tensor(np.asarray(s["edges"], dtype=np.float64), device=dev)
    nb = edges.numel() - 1
    ded = torch.as_tensor(np.asarray(TE.OPT["dtable"]["edges"], dtype=np.float64), device=dev)
    dtab = torch.ones(nc, ded.numel() - 1, dtype=torch.float64, device=dev)
    for c_, v_ in TE.OPT["dtable"]["T"].items():
        dtab[cells.index(int(c_))] = torch.as_tensor(np.asarray(v_, dtype=np.float64), device=dev)
    pars = {t: GG.G.par4(v) for t, v in th.items()}
    acc = {t: torch.zeros(nc * nb, 3, dtype=torch.float64, device=dev) for t in th}
    t0 = time.time()
    for bi, (pool, extras, seedlist) in enumerate(blocks()):
        P = GG.pool_to_device(pool)
        n_pool = int(pool["n"])
        m = GG.make_model("J", P, np.arange(n_pool, dtype=np.int64), [int(v) for v in seedlist], n_rep=1, weights=None)
        w1 = torch.as_tensor(np.ascontiguousarray(extras["w1"]), device=dev)
        off = 0
        with torch.no_grad():
            for ch in m["chunks"]:
                n = int(ch["n"])
                eps = TT.pass_weight(ch)
                dgen = torch.as_tensor(TT.get_pre(ch)["d_gen"], device=dev)
                tbin = torch.bucketize(dgen, ded[1:-1].contiguous(), right=True)
                for t in th:
                    b, mass, p1, p2 = GG.chunk_entries("J", ch, pars[t])
                    lo_r, hi_r = torch.minimum(p1, p2), torch.maximum(p1, p2)
                    ok = (b >= 0) & (mass >= float(s["edges"][0])) & (mass < float(s["edges"][-1])) & (lo_r >= TE.STEP_LO) & (hi_r >= TE.STEP_HI)
                    row0 = torch.div(b, per, rounding_mode="floor")
                    w = w1[off:off + n] * dtab[row0.clamp(min=0), tbin] * eps
                    ib = torch.clamp(torch.searchsorted(edges, mass[ok].contiguous(), right=True) - 1, 0, nb - 1)
                    flat = row0[ok] * nb + ib
                    x, ww = (mass - M0)[ok], w[ok]
                    a = acc[t]
                    a[:, 0].index_add_(0, flat, ww)
                    a[:, 1].index_add_(0, flat, ww * x)
                    a[:, 2].index_add_(0, flat, ww * x * x)
                off += n
        GG.free(m)
        TT.STATE["last"] = None
        del P, w1
        torch.cuda.empty_cache()
        tl("my pass: block %d, %d pairs, %.0f s" % (bi, n_pool, time.time() - t0))
    idx = [cells.index(c) for c in CELLS]
    return {t: acc[t].reshape(nc, nb, 3).cpu().numpy()[idx] for t in th}, np.asarray(s["edges"], float), tuple(s["win"])


def bin_fit(d, ss, f, x):
    k = np.ones_like(d)
    for _ in range(4):
        wgt = 1.0 / np.maximum(d + k * k * ss, 1.0)
        A = np.stack([f, ss, x * ss], axis=1)
        p = np.linalg.solve(A.T @ (A * wgt[:, None]), A.T @ (wgt * d))
        k = p[1] + p[2] * x
    return p, (d - A @ p) * np.sqrt(wgt)


def window_var(n, s1, s2):
    N = n.sum()
    mu = s1.sum() / N
    return N, mu, s2.sum() / N - mu * mu


def main():
    t0 = time.time()
    th = thetas()
    TE, blocks, table = setup()
    tl("trusted pass (tp_engine.run, W1.after.all) at %d parameter sets; opening-angle table %s" % (len(th), table))
    TE.OPT["hist"] = ("zh", "W1.after.all")
    trusted = TE.run(blocks(), th, {t: ["W1.after.all"] for t in th}, log=lambda b, n: tl("trusted: block %d, %d pairs" % (b, n)))
    fshare = TE.LAST["hist"][[TE.LAST["cells"].index(c) for c in CELLS]]
    hist, edges, win = my_pass(TE, blocks, th)
    cen = 0.5 * (edges[1:] + edges[:-1])
    inw = (cen > win[0]) & (cen < win[1])
    kj1 = 0.0
    for t in th:
        for i, c in enumerate(CELLS):
            a = hist[t][i][inw].sum(axis=0)
            mine = np.array([a[0], a[1] + M0 * a[0], a[2] + 2 * M0 * a[1] + M0 * M0 * a[0]])
            tr = trusted[(t, "W1.after.all")][c]
            ref = np.array([tr[TE.SUMS[1]], tr[TE.SUMS[2]], tr[TE.SUMS[3]]])
            kj1 = max(kj1, float(np.max(np.abs(mine / ref - 1.0))))
    kj1b = float(np.max(np.abs(hist["zh"][:, :, 0] / np.maximum(fshare, 1e-300) - 1.0)[fshare > 0]))
    tl("KJ1 largest relative difference to the trusted engine's window sums: %.2e (%s); my histogram against the engine's own at zh: %.2e"
       % (kj1, "pass" if kj1 < 1e-9 else "FAIL", kj1b))
    out = {"label": "probe; the J/psi spectrum per 10 MeV bin under the rule, data against three models", "thetas": {k: v.tolist() for k, v in th.items()},
           "opening_angle_table": table, "KJ1": {"largest_relative_difference": kj1, "histogram_against_engine": kj1b, "pass": bool(kj1 < 1e-9)},
           "sums_names": list(TE.SUMS), "cells": {}}
    if kj1 >= 1e-9:
        json.dump(out, open(os.path.join(HERE, "rn_j_shape.json"), "w", encoding="utf-8"), indent=1)
        raise SystemExit("KNOWN ANSWER FAILED: stop.")
    cache = np.load(os.path.join(TP, "layer_all_cs0", "cache.npz"))
    osj, ssj = cache["os_J"], cache["ss_J"]
    xn = (cen - M0) / (0.5 * (edges[-1] - edges[0]))
    use = (cen > 2.70) & (cen < 3.50)
    keep = {}
    tot = {t: {r: np.zeros(3) for r in REGIONS} for t in th}
    for i, c in enumerate(CELLS):
        d, d1, d2 = osj[i, 0], osj[i, 1], osj[i, 2]
        s, s1, s2 = ssj[i, 0], ssj[i, 1], ssj[i, 2]
        rec = {}
        for t in th:
            h = hist[t][i]
            f = h[:, 0] / h[use, 0].sum()
            p, pull = bin_fit(d[use], s[use], f[use], xn[use])
            k = p[1] + p[2] * xn
            sig, sig1, sig2 = d - k * s, d1 - k * s1, d2 - k * s2
            vard = d + k * k * s
            R, eR = [], []
            for w in WS:
                sl = (cen > 3.10 - w) & (cen < 3.10 + w)
                N, mu, v = window_var(sig[sl], sig1[sl], sig2[sl])
                Nm, mum, vm = window_var(h[sl, 0], h[sl, 1], h[sl, 2])
                nbn = np.maximum(d[sl], 1.0)
                xb, x2b = d1[sl] / nbn, d2[sl] / nbn
                dv = (x2b - 2 * mu * xb + mu * mu - v) / N
                R.append(float(v / vm))
                eR.append(float(np.sqrt(np.sum(vard[sl] * dv * dv)) / vm))
            regs = {}
            for lo, hi in REGIONS:
                mk = (cen > lo) & (cen < hi)
                ds, dm, e2 = sig[mk].sum(), p[0] * f[mk].sum(), vard[mk].sum()
                regs["%.2f-%.2f" % (lo, hi)] = [float(ds / dm), float(np.sqrt(e2) / dm), float(f[mk].sum() / f[inw].sum())]
                tot[t][(lo, hi)] += np.array([ds, e2, dm])
            rec[t] = {"N": float(p[0]), "k0": float(p[1]), "k1": float(p[2]), "chi2": float(pull @ pull), "nbin": int(use.sum()), "npar": 3,
                      "chi2_window_bins": float(pull[inw[use]] @ pull[inw[use]]), "R": R, "eR": eR, "regions": regs,
                      "background_share_in_window": float((k * s)[inw].sum() / d[inw].sum())}
            keep["pull_%s_%d" % (t, c)] = pull
            keep["sig_%s_%d" % (t, c)] = sig
            keep["err_%s_%d" % (t, c)] = np.sqrt(vard)
            keep["model_%s_%d" % (t, c)] = p[0] * f
        out["cells"][str(c)] = rec
        print("cell %2d" % c + "".join("  %s: chi2 %6.1f (window %5.1f)  R(.05) %.3f R(.10) %.3f R(.15) %.3f+-%.3f  B %.3f"
                                        % (t, rec[t]["chi2"], rec[t]["chi2_window_bins"], rec[t]["R"][1], rec[t]["R"][3], rec[t]["R"][4], rec[t]["eR"][4],
                                           rec[t]["background_share_in_window"]) for t in th), flush=True)
    out["regions_all_cells"] = {t: {"%.2f-%.2f" % r: [float(v[0] / v[2]), float(np.sqrt(v[1]) / v[2])] for r, v in tot[t].items()} for t in th}
    for t in th:
        print("regions, eight cells, %s: " % t + "  ".join("%s %.4f+-%.4f" % (k, v[0], v[1]) for k, v in out["regions_all_cells"][t].items()), flush=True)
    inner = ("2", "3", "7", "8")
    cz = {c: out["cells"][c] for c in inner}
    ra = out["regions_all_cells"]["zh"]
    sh = tot["zh"][(3.05, 3.08)] + tot["zh"][(3.12, 3.15)]
    shr, she = float(sh[0] / sh[2]), float(np.sqrt(sh[1]) / sh[2])
    pk = ra["3.08-3.12"]
    out["windows_GeV"] = list(WS)
    out["PJ1"] = {"chi2_zh": {c: cz[c]["zh"]["chi2"] for c in inner}, "hit": bool(sum(cz[c]["zh"]["chi2"] > 160 for c in inner) >= 3)}
    out["PJ2"] = {"n_minus_zh": {c: cz[c]["n"]["chi2"] - cz[c]["zh"]["chi2"] for c in inner}, "hit": bool(sum(cz[c]["n"]["chi2"] < cz[c]["zh"]["chi2"] for c in inner) >= 3)}
    out["PJ3"] = {"peak": pk, "shoulders": [shr, she], "hit": bool((pk[0] - 1) > 2 * pk[1] and (1 - shr) > 2 * she)}
    r2 = out["cells"]["2"]["zh"]["R"]
    out["PJ4"] = {"R_0.05": r2[1], "R_0.15": r2[4], "hit": bool(r2[4] - r2[1] > 0.02)}
    out["PJ5"] = {"w_minus_zh": {c: cz[c]["w"]["chi2"] - cz[c]["zh"]["chi2"] for c in inner}, "hit": bool(all(cz[c]["w"]["chi2"] > cz[c]["zh"]["chi2"] for c in inner))}
    out["wall_s"] = time.time() - t0
    for key in ("PJ1", "PJ2", "PJ3", "PJ4", "PJ5"):
        print(key, json.dumps(out[key]))
    np.savez(os.path.join(HERE, "rn_j_shape.npz"), centres=cen, cells=np.array(CELLS), os=osj[:, 0], ss=ssj[:, 0],
             **{"hist_%s" % t: hist[t] for t in th}, **keep)
    json.dump(out, open(os.path.join(HERE, "rn_j_shape.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
