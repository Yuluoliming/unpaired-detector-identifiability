# -*- coding: utf-8 -*-
"""Per-cell mass histograms of the J/psi model at three thetas (probe level, sandbox seeds; numbers not to be quoted).
Written 2026-12-03 BEFORE the runs.

Model exactly as jtc_table.json: loose pool (generator cut 7.0/12.0), weights W1, steps (softer >= 8, harder >= 13 GeV)
on the corrected pT after kernel and correction layer, the cell from the corrected pair pT and |eta|, blocks of ~5M
pairs with seed lists [seed, block] (seed 20261204 real, 20261299 smoke), the kernel pass is run AT each theta (no
derivative table).  Per cell: sum w and sum w^2 per bin of the corrected pair mass, 10 MeV bins (95, 2.60-3.55, the
background layer's SETUP["J"]["edges"]) and 5 MeV bins (190), for all pairs of the cell that pass the steps and lie in
the range; also the exact unbinned window (2.95-3.25) sums of kbackend (n_tot, n_win, sum m, m^2, qv, qv^2) and their
w^2 counterpart.

Known answers (lines written before running).
 H1  At theta_0 the exact window sums reproduce jtc_table.json["theta0"]: n, fw, mean, charge to relative 1e-9
     (charge: 1e-9 absolute), var to relative 1e-8 (the cancellation sum_m2/n - mean^2 is 1e4 at J/psi widths; the J/psi
     table's own reproduction showed 4e-9).  The histogram's window bins (30 of 10 MeV, 60 of 5 MeV; the window edges are
     bin edges) have sum w = n_win to 1e-9.  Mean and variance from bin centres: the variance is too large by
     h^2/12 = 8.3e-6 GeV^2 (10 MeV bins, 0.4-1.1 percent of the variance 7.7e-4-2.9e-3) or 2.1e-6 (5 MeV, 0.1-0.3
     percent), the mean differs by less than 0.3 MeV (10 MeV) and 0.1 MeV (5 MeV); after Sheppard's correction
     (variance - h^2/12) the variance agrees to 1 percent of itself (10 MeV) and 0.3 percent (5 MeV).  Probability 0.8.
 H2  At theta_A and theta_B the exact window mean and variance are compared with base + derivative x theta of
     jtc_table.json.  The line: the step check of the table (its derivatives at 2 percent and 1 percent of the prior,
     the extras of jtc_build.py) gives, for each (parameter, cell, quantity) with a response, c = (d2/d1 - 1) / (3 h^2),
     the curvature of the central difference; the cubic term at theta is c d theta^3; the line is
     max(3 x the model's sampling error, sum_k |c_k d_k theta_k^3|).  This only sees odd terms; even terms are not seen
     by central differences, so it can underestimate.  The differences are reported in units of the data's statistical
     errors (kstage.json) whether or not they pass.  Probability that every cell passes both quantities at both
     thetas: 0.35 (kappa is far from the origin; the steps make the response nonlinear).
 Predictions on the readings: the mean and variance differences of the linear table at theta_A are above one data
     error in at least two cells for the variance (0.6); the 10 MeV bin sums at the first and last bin of the range are
     lower by more than 20 percent in the standard pool than in a pool with the generator band widened to 2.50-3.65,
     and by less than 1 percent from the 4th bin on (0.6).

usage: python -B jmh_build.py     env JMH_MODE = smoke | real
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TAB = os.path.join(os.path.dirname(HERE), "2026-12-03_jpsi_table_cut_after_kernel")
sys.path.insert(0, TAB)
import jtc_engine as E  # noqa: E402

C = E.C
import torch  # noqa: E402

MODE = os.environ.get("JMH_MODE", "smoke")
SMOKE = MODE == "smoke"
SEED = 20261299 if SMOKE else 20261204
CELLS8 = (2, 3, 7, 8, 12, 13, 17, 18)
TH = {"theta_0": np.zeros(12),
      "theta_A": np.array([8.907720e-04, 1.431623e-01, -2.656586e-03, 2.719059e-04, 1.664424e-04, -1.361674e-03, 1.187071e-03, 1.482207e-01, 6.100193e-03, 4.302233e-03, 5.587114e-05, -2.701891e-03]),
      "theta_B": np.array([9.164345e-04, 8.877958e-02, -4.065772e-03, 1.384057e-03, 1.505565e-04, -3.461914e-04, 1.109540e-03, 1.232319e-01, 1.423394e-03, 9.312444e-03, -9.093665e-05, -3.172307e-03])}


def tl(m):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def run_hist(blocks, thetas, log=None):
    import g3fit3_gpu as GG
    import kbackend as KB
    BL = KB.BL
    s = BL.SETUP["J"]
    cells = BL.ALL_J
    nc, per = len(cells), 12
    if "ready" not in C._GG:
        GG.setup(); C._GG["ready"] = True
    dev = GG.S["dev"]
    e10 = torch.as_tensor(s["edges"], device=dev)
    e5 = torch.as_tensor(np.round(np.arange(2.60, 3.5501, 0.005), 3), device=dev)
    nb10, nb5 = e10.numel() - 1, e5.numel() - 1
    win = torch.as_tensor(np.array([s["win"][0], s["win"][1]]), device=dev)
    pars = {t: GG.G.par4(v) for t, v in thetas.items()}
    acc = {t: {"std": torch.zeros(nc, 6, dtype=torch.float64, device=dev), "wsq": torch.zeros(nc, dtype=torch.float64, device=dev),
               "h10": torch.zeros(nc * nb10, 2, dtype=torch.float64, device=dev), "h5": torch.zeros(nc * nb5, 2, dtype=torch.float64, device=dev)} for t in thetas}
    for bi, (pool, extras, seedlist) in enumerate(blocks):
        P = GG.pool_to_device(pool)
        n_pool = int(pool["n"])
        m = GG.make_model("J", P, np.arange(n_pool, dtype=np.int64), [int(v) for v in seedlist], n_rep=1, weights=None)
        w1 = torch.as_tensor(extras["w1"], device=dev)
        off = 0
        with torch.no_grad():
            for ch in m["chunks"]:
                n = int(ch["n"])
                for t in thetas:
                    b, mass, p1, p2 = GG.chunk_entries("J", ch, pars[t])
                    ok = (b >= 0) & (mass >= float(s["edges"][0])) & (mass < float(s["edges"][-1]))
                    ok = ok & (torch.minimum(p1, p2) >= E.STEP_LO) & (torch.maximum(p1, p2) >= E.STEP_HI)
                    row = torch.div(b, per, rounding_mode="floor")
                    qv = torch.where(ch["pos1"], 1.0 / p1 - 1.0 / p2, 1.0 / p2 - 1.0 / p1)
                    w = torch.where(ok, w1[off:off + n], torch.zeros(n, dtype=torch.float64, device=dev))
                    inwin = ok & (mass >= win[0]) & (mass < win[1])
                    ww = torch.where(inwin, w, torch.zeros_like(w))
                    cols = torch.stack([w, ww, ww * mass, ww * mass * mass, ww * qv, ww * qv * qv], dim=1)
                    a = acc[t]
                    for j in range(6):
                        a["std"][:, j].index_add_(0, row[ok], cols[ok, j])
                    a["wsq"].index_add_(0, row[ok], (ww * ww)[ok])
                    mm = mass[ok].contiguous()
                    for key, edges, nb in (("h10", e10, nb10), ("h5", e5, nb5)):
                        ib = torch.clamp(torch.bucketize(mm, edges, right=True) - 1, 0, nb - 1)
                        flat = row[ok] * nb + ib
                        a[key][:, 0].index_add_(0, flat, w[ok])
                        a[key][:, 1].index_add_(0, flat, w[ok] * w[ok])
                off += n
        GG.free(m)
        del P, w1
        torch.cuda.empty_cache()
        if log:
            log(bi, n_pool)
    out = {}
    for t, a in acc.items():
        sd, ws = a["std"].cpu().numpy(), a["wsq"].cpu().numpy()
        o = {"cells": {}}
        for i, c in enumerate(cells):
            if c not in CELLS8:
                continue
            o["cells"][int(c)] = {"std": {C.SUMS[j]: float(sd[i, j]) for j in range(6)}, "win_sum_w2": float(ws[i]),
                                  "h10_w": a["h10"][:, 0].cpu().numpy().reshape(nc, nb10)[i].tolist(), "h10_w2": a["h10"][:, 1].cpu().numpy().reshape(nc, nb10)[i].tolist(),
                                  "h5_w": a["h5"][:, 0].cpu().numpy().reshape(nc, nb5)[i].tolist(), "h5_w2": a["h5"][:, 1].cpu().numpy().reshape(nc, nb5)[i].tolist()}
        out[t] = o
    return out


def main():
    t0 = time.time()
    rec5 = np.load(C.REC5); rec5 = {k: rec5[k] for k in rec5.files}
    n_hi, n_lo = (3, 2) if SMOKE else (200, 50)
    hi, lo = C.files(n_hi, n_lo)
    files = [(p, False) for p in hi] + [(p, True) for p in lo]
    mult = (len(lo) * C.RHO + len(hi)) / (len(lo) * C.RHO)
    blocks = ((pool, {"w1": ex["w1"]}, sl) for pool, ex, sl in E.blocks_from_files(files, rec5, (7.0, 12.0), 5_000_000, mult, SEED))
    out = run_hist(blocks, TH, log=lambda b, n: tl("block %d (%d pairs) %.0f s" % (b, n, time.time() - t0)))
    tag = "_smoke" if SMOKE else ""
    json.dump({"seed": SEED, "mode": MODE, "n_hi": len(hi), "n_lo": len(lo), "edges10": np.round(np.arange(2.60, 3.5501, 0.01), 3).tolist(),
               "edges5": np.round(np.arange(2.60, 3.5501, 0.005), 3).tolist(), "thetas": {k: v.tolist() for k, v in TH.items()}, "out": {t: {str(c): v for c, v in o["cells"].items()} for t, o in out.items()},
               "wall_s": time.time() - t0}, open(os.path.join(HERE, "jmh_hist%s.json" % tag), "w"))
    tl("wrote jmh_hist%s.json, %.0f s" % (tag, time.time() - t0))
    return out


if __name__ == "__main__":
    main()
