# -*- coding: utf-8 -*-
"""The model side of the phi-binned sandbox: window sums per (cell, phi bin, class) at 50 thetas, and the J/psi mass
histograms on a grid of kappa (probe level, sandbox seeds; numbers not to be quoted).

Pools, weights, cuts and seed protocol are the ones of the tables at the solution
(probes/2026-12-03_tables_at_solution: Z = ZTG1-r part files [:24] weighted A x T x U, one block, seed [20261129];
J/psi = loose pool of 200 hi + 50 lo JPG2 files, W1, steps after the kernel, 5M-pair blocks, seed 20261204), so that
the sums of this script added over phi and class must reproduce those tables (known answer KA1).

Thetas (ids):
  A              theta_ref of the tables (kbase2's solution)
  B              A with the four c, s set to zero: the expansion point of the phi-binned derivatives
  Bp<k>+/-       B +- H[k],  H = 1 percent of the prior for a, kappa, eps and 10 percent for c, s, d
  Ap<k>+/-       A +- H[k]            k in (c_g0, s_g0, c_g1, s_g1): the same derivative at the other point
  Bs<k>+/-       B +- 1 percent       k in (c, s): the table builders' step
  Bx<k>+/-       B +- one prior       k in (c, s): an exact pass far away
  K<i>  (J only) B with kappa_g0 = kappa_g1 = KGRID[i]; mass histograms in 1 MeV bins over 2.60-3.55 (also for A, B)

Known answers, written before any run (2026-12-03):
  KA1  sums at A added over phi and class give n, mean, variance and charge of zt_table.json / jtc_table.json
       ["theta0"] to 1e-9 relative (charge 1e-9 absolute), every cell.
  KA2  (J) the 1 MeV histogram at A rebinned by ten equals jmh_hist.json out.theta_A h10_w to 1e-9 of the cell's
       largest bin, and its window bins add up to the fine sums' n to 1e-9.
usage:  PHI_MODE=smoke|real  python -B phi_model.py     (no command-line arguments: kv5 reads argv)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODE = os.environ.get("PHI_MODE", "smoke")
SMOKE = MODE == "smoke"
os.environ["ZT_MODE"] = MODE
os.environ["JTC_MODE"] = MODE
sys.path.insert(0, HERE)
TDIR = os.path.join(os.path.dirname(HERE), "2026-12-03_tables_at_solution")
sys.path.insert(0, TDIR)
import fine_engine as FE  # noqa: E402

TAG = "_smoke" if SMOKE else ""
P = FE.PRIORS
CS = (2, 3, 8, 9)
H = np.where(np.isin(np.arange(12), (2, 3, 4, 8, 9, 10)), 0.10, 0.01) * P
KGRID = (0.00, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.21)
HEDGES = np.round(np.arange(2.60, 3.55 + 5e-4, 0.001), 3)


def tl(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def unit(k, v):
    t = np.zeros(12)
    t[k] = v
    return t


def thetas(tref, res):
    tb = tref.copy()
    tb[list(CS)] = 0.0
    th = {"A": tref.copy(), "B": tb.copy()}
    for k in range(12):
        for sg, ss in ((1, "+"), (-1, "-")):
            th["Bp%d%s" % (k, ss)] = tb + unit(k, sg * H[k])
    for k in CS:
        for sg, ss in ((1, "+"), (-1, "-")):
            th["Ap%d%s" % (k, ss)] = tref + unit(k, sg * H[k])
            th["Bs%d%s" % (k, ss)] = tb + unit(k, sg * 0.01 * P[k])
            th["Bx%d%s" % (k, ss)] = tb + unit(k, sg * P[k])
    hid = []
    if res == "J":
        for i, kap in enumerate(KGRID):
            t = tb.copy()
            t[1] = t[7] = kap
            th["K%d" % i] = t
            hid.append("K%d" % i)
        hid += ["A", "B"]
    return th, tuple(hid)


def ka1(res, out, table):
    """Largest deviation of the phi- and class-summed sums at A from the table's base numbers."""
    a = out["sums"]["A"].sum(axis=(1, 2))
    worst = {"n": 0.0, "mean": 0.0, "var": 0.0, "charge": 0.0}
    for i, c in enumerate(out["cells"]):
        t = table.get(str(c))
        if t is None:
            continue
        n = a[i, 0]
        mx = a[i, 1] / n
        mine = {"n": n, "mean": mx + FE.M0[res], "var": a[i, 2] / n - mx * mx, "charge": a[i, 3] / n}
        for k in worst:
            d = abs(mine[k] - t[k]) if k == "charge" else abs(mine[k] / t[k] - 1.0)
            worst[k] = max(worst[k], float(d))
    return worst


def run_z():
    import zt_build_ref as ZB
    t0 = time.time()
    pool, W, nf = ZB.build_pool()
    tref = np.array(ZB.TREF, float)
    th, _ = thetas(tref, "Z")
    tl("Z %s: %d files, %d pairs, %d thetas, seed %s" % (MODE, nf, pool["n"], len(th), ZB.SEED))
    out = FE.run("Z", [(pool, W, ZB.SEED)], th, "ATU", log=lambda b, n: tl("Z pass done, %.0f s" % (time.time() - t0)))
    tab = json.load(open(os.path.join(TDIR, "zt_table%s.json" % TAG), encoding="utf-8"))
    assert np.allclose(tab["theta_ref"], tref, rtol=0, atol=1e-15)
    k1 = ka1("Z", out, tab["theta0"])
    tl("Z KA1 (sum over phi and class vs zt_table): %s" % {k: "%.1e" % v for k, v in k1.items()})
    ids = sorted(out["sums"])
    np.savez(os.path.join(HERE, "phi_model_Z%s.npz" % TAG), ids=np.array(ids), cells=np.array(out["cells"]),
             sums=np.stack([out["sums"][t] for t in ids]), thetas=np.stack([th[t] for t in ids]), tref=tref, H=H)
    return {"KA1": k1, "n_pairs": int(pool["n"]), "seed": [int(v) for v in ZB.SEED], "n_theta": len(th), "wall_s": time.time() - t0}


def run_j():
    import jtc_build_ref as JB
    E, C = JB.E, JB.C
    t0 = time.time()
    seed = 20261299 if SMOKE else 20261204
    n_hi, n_lo = (3, 2) if SMOKE else (200, 50)
    rec5 = np.load(C.REC5)
    rec5 = {k: rec5[k] for k in rec5.files}
    files, hi, lo = JB.file_list(n_hi, n_lo)
    mult = JB.mult_for(hi, lo)
    tref = np.array(JB.TREF, float)
    th, hid = thetas(tref, "J")
    tl("J %s: %d hi + %d lo files, multiplier %.2f, %d thetas (%d with histograms), seed %d" % (MODE, len(hi), len(lo), mult, len(th), len(hid), seed))
    out = FE.run("J", E.blocks_from_files(files, rec5, (7.0, 12.0), 5_000_000, mult, seed), th, "w1", hist_ids=hid,
                 hist_edges=HEDGES, log=lambda b, n: tl("J block %d, %d pairs, %.0f s" % (b, n, time.time() - t0)))
    tab = json.load(open(os.path.join(TDIR, "jtc_table%s.json" % TAG), encoding="utf-8"))
    assert np.allclose(tab["theta_ref"], tref, rtol=0, atol=1e-15)
    k1 = ka1("J", out, tab["theta0"])
    tl("J KA1 (sum over phi vs jtc_table): %s" % {k: "%.1e" % v for k, v in k1.items()})
    # KA2
    jm = json.load(open(os.path.join(os.path.dirname(HERE), "2026-12-03_jpsi_model_histograms", "jmh_hist%s.json" % TAG), encoding="utf-8"))
    hA = out["hist"]["A"][:, :, 0]
    win = (HEDGES[:-1] >= 2.95 - 1e-9) & (HEDGES[:-1] < 3.25 - 1e-9)
    k2a, k2b = 0.0, 0.0
    for i, c in enumerate(out["cells"]):
        ref = jm["out"]["theta_A"].get(str(c))
        if ref is None:
            continue
        r10 = np.asarray(ref["h10_w"], float)
        mine = hA[i].reshape(-1, 10).sum(axis=1)
        k2a = max(k2a, float(np.max(np.abs(mine - r10)) / r10.max()))
        k2b = max(k2b, float(abs(hA[i][win].sum() / out["sums"]["A"][i, :, :, 0].sum() - 1.0)))
    tl("J KA2: rebinned histogram vs jmh_hist %.1e ; window bins vs fine sums %.1e" % (k2a, k2b))
    ids = sorted(out["sums"])
    np.savez(os.path.join(HERE, "phi_model_J%s.npz" % TAG), ids=np.array(ids), cells=np.array(out["cells"]),
             sums=np.stack([out["sums"][t] for t in ids]), thetas=np.stack([th[t] for t in ids]), tref=tref, H=H,
             hist_ids=np.array(hid), hist=np.stack([out["hist"][t] for t in hid]), hist_edges=HEDGES, kgrid=np.array(KGRID))
    return {"KA1": k1, "KA2": {"rebinned_vs_jmh": k2a, "window_vs_fine": k2b}, "seed": seed, "n_hi": len(hi), "n_lo": len(lo),
            "n_theta": len(th), "wall_s": time.time() - t0}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    which = os.environ.get("PHI_RES", "ZJ")
    rep = {"mode": MODE, "H": H.tolist(), "kgrid": list(KGRID)}
    if "Z" in which:
        rep["Z"] = run_z()
    if "J" in which:
        rep["J"] = run_j()
    line = lambda d: all(v < 1e-9 for v in d.values())
    rep["tests"] = {("KA1_" + r): bool(line(rep[r]["KA1"])) for r in ("Z", "J") if r in rep}
    if "J" in rep:
        rep["tests"]["KA2"] = bool(line(rep["J"]["KA2"]))
    tl(str(rep["tests"]))
    with open(os.path.join(HERE, "phi_model%s.json" % TAG), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)


if __name__ == "__main__":
    main()
