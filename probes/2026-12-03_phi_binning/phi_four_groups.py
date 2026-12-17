# -*- coding: utf-8 -*-
"""Does one first harmonic per FOUR |eta| groups describe the Z mean rows?  (probe, sandbox; Z only)

phi_analyse.py: after c, s for two groups the Z mean rows have chi2 2151 / 139; the misfit sits in the rows with a
muon at |eta| >= 1.2 and differs between cells (8, 9 against 13, 14), i.e. it changes with |eta| inside the endcap
group.  The frozen engine applies the correction layer in four |eta| groups (edges 0.6, 1.2, 1.8, 2.4) and the
twelve parameters are repeated two by two (g3fit.par4).  Here c and s are given their own value in each of the four
groups (8 parameters); rows, classes, pool, weights and seed are phi_model.py's.

Known answer KF1: the engine's own form {name: four values} with the pairs equal gives the sums of id "B"
(phi_model_Z.npz) exactly (same draws): largest relative difference of the sums below 1e-12.
Written before the run (2026-12-03):
  G1 (0.5)  with c, s per four groups the chi2 of the Z mean rows (2151 with two groups) drops below 1000.
  G2 (0.6)  it stays above 400 (chi2 / dof > 3): |eta| alone is not the missing structure.
usage: PHI_MODE=real python -B phi_four_groups.py -> phi_four_groups.json, phi_model_Z4.npz
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODE = os.environ.get("PHI_MODE", "smoke")
os.environ["ZT_MODE"] = MODE
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "2026-12-03_tables_at_solution"))
import fine_engine as FE  # noqa: E402
import phi_analyse as PA  # noqa: E402

TAG = "_smoke" if MODE == "smoke" else ""
STEP = {"c": (2e-4, 2e-4, 8e-4, 8e-4), "s": (2e-4, 2e-4, 8e-4, 8e-4)}        # 10 percent of the prior of the group's parent


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import zt_build_ref as ZB
    import g3fit3_gpu as GG
    FE.layout("Z")
    t0 = time.time()
    pool, W, nf = ZB.build_pool()
    tb = np.array(ZB.TREF, float)
    tb[[2, 3, 8, 9]] = 0.0
    base = {k: np.array(v, float) for k, v in GG.G.par4(tb).items()}
    th = {"B4": {k: v.copy() for k, v in base.items()}}
    for nm in ("c", "s"):
        for g in range(4):
            for sg, ss in ((1, "+"), (-1, "-")):
                d = {k: v.copy() for k, v in base.items()}
                d[nm][g] += sg * STEP[nm][g]
                th["%s%d%s" % (nm, g, ss)] = d
    out = FE.run("Z", [(pool, W, ZB.SEED)], th, "ATU")
    print("Z %s: %d pairs, %d thetas, %.0f s" % (MODE, pool["n"], len(th), time.time() - t0), flush=True)
    ref = np.load(os.path.join(HERE, "phi_model_Z%s.npz" % TAG))
    refB = ref["sums"][[str(t) for t in ref["ids"]].index("B")]
    kf1 = float(np.max(np.abs(out["sums"]["B4"] - refB) / np.maximum(np.abs(refB), 1e-300)[...]))
    print("KF1 largest relative difference from id B: %.1e" % kf1)
    np.savez(os.path.join(HERE, "phi_model_Z4%s.npz" % TAG), ids=np.array(sorted(th)), sums=np.stack([out["sums"][t] for t in sorted(th)]))

    # rows as phi_analyse builds them, with the eight four-group derivatives attached
    S, H, D = PA.load("Z")
    R = PA.build("Z", S, H, D)
    cells = [int(c) for c in ref["cells"]]
    sel = [cells.index(c) for c in PA.USE["Z"]]
    mB, eB, neff = PA.model_stats(S["B"])
    ds, de, dn = PA.data_stats(D["os"])
    ok = (dn >= PA.NMIN) & (neff >= PA.NMIN)
    cols = []
    for nm in ("c", "s"):
        for g in range(4):
            p_ = PA.model_stats(out["sums"]["%s%d+" % (nm, g)][sel])[0]
            m_ = PA.model_stats(out["sums"]["%s%d-" % (nm, g)][sel])[0]
            col = []
            for st in PA.STATS:
                m = ok & np.isfinite(ds[st]) & np.isfinite(mB[st]) & (de[st] > 0)
                col += ((p_[st] - m_[st]) / (2.0 * STEP[nm][g]))[m].tolist()
            cols.append(np.array(col))
    J8 = np.stack(cols, axis=1)               # order c0 c1 c2 c3 s0 s1 s2 s3
    names8 = ["c_%d" % g for g in range(4)] + ["s_%d" % g for g in range(4)]

    def fit(mask, Jm):
        e2 = R["ed"][mask] ** 2 + R["em"][mask] ** 2
        w = 1.0 / e2
        nm_, g = np.unique(R["grp"][mask], return_inverse=True)
        Jd, yd = PA.demean(Jm[mask], w, g, nm_.size), PA.demean(R["y"][mask], w, g, nm_.size)
        F = (Jd * w[:, None]).T @ Jd
        cov = np.linalg.inv(F)
        t_ = cov @ (Jd.T @ (w * yd))
        r = yd - Jd @ t_
        return t_, np.sqrt(np.diag(cov)), float(np.sum(w * r * r)), int(mask.sum() - nm_.size - Jm.shape[1]), r, w

    J4 = np.stack([R["J"][("B", k)] for k in PA.CS], axis=1)
    res = {}
    for name, mask in (("Z mean", R["stat"] == "mean"), ("Z mean+charge", R["stat"] != "var")):
        t2, s2, c2, n2, _, _ = fit(mask, J4)
        t4, s4, c4, n4, r4, w4 = fit(mask, J8)
        res[name] = {"two_groups": {"chi2": c2, "ndf": n2, "theta": t2.tolist(), "sigma": s2.tolist()},
                     "four_groups": {"chi2": c4, "ndf": n4, "names": names8, "theta": t4.tolist(), "sigma": s4.tolist()}}
        print("%-14s two groups chi2 %.1f / %d   four groups chi2 %.1f / %d" % (name, c2, n2, c4, n4))
        print("    " + "  ".join("%s %+.2e+-%.1e" % (a, b, c) for a, b, c in zip(names8, t4, s4)))
        if name == "Z mean":
            grp = R["grp"][mask]
            per = {g_: [float(np.sum(w4[grp == g_] * r4[grp == g_] ** 2)), int((grp == g_).sum())] for g_ in np.unique(grp)}
            res["per_group_four"] = per
            print("    per group (cell|class): " + "  ".join("%s %.0f" % (k.split("|", 2)[2], v[0]) for k, v in per.items()))
    chi4 = res["Z mean"]["four_groups"]["chi2"]
    tests = {"KF1": bool(kf1 < 1e-12), "G1": bool(chi4 < 1000.0), "G2": bool(chi4 > 400.0)}
    print(tests)
    with open(os.path.join(HERE, "phi_four_groups%s.json" % TAG), "w", encoding="utf-8") as f:
        json.dump({"label": "probe, sandbox; numbers not to be quoted", "KF1": kf1, "fits": res, "tests": tests,
                   "steps": STEP, "wall_s": time.time() - t0}, f, indent=1)


if __name__ == "__main__":
    main()
