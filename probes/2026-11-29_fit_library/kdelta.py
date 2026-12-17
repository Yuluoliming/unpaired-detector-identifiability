# -*- coding: utf-8 -*-
"""Decision 1 of the fit library: the free-luminosity design and its sigma_delta.

The design (2026-11-29) is N_m,c = L M_c (1 + delta_c) with L the free luminosity, one Gaussian delta_c per cell
of width sigma_delta = 20 per cent (Z) and 30 per cent (J/psi), with 5 per cent and infinite as controls.  The
known answer, written in the design before any fit: at 20/30 per cent the twelve parameters agree with the
free-per-cell-yield fit to better than 0.1 sigma.  kfit.py carries N_m per cell and the prior row
(N_m,c/(L M_c) - 1)/sigma_delta, so sigma_delta = infinity is exactly the free-yield fit.

Predictions, written before the run:
  D1  the design rows reproduce kjoint.json's twelve parameters to 0.01 sigma (the kjoint solution was fit with
      them, so this checks the re-implementation, not the physics);
  D2  the free-yield limit shifts the twelve by less than 0.1 sigma (the design's own known answer, which its
      note expects to hold because the 20/30 per cent prior is looser than the data's per-cell precision);
  D3  the 5 per cent rows move at least one parameter by more than 0.2 sigma and raise chi2;
  D4  at the design rows the fitted delta_c stay inside one prior width in at least 80 per cent of the cells
      (if they do, the prior is not binding).

Known answers written before the run:
  K1  the design variant start point is a stationary point: chi2 at the adopted par and after one GN step agree
      to 0.01 sigma (D1 is the same statement in parameter space);
  K2  chi2(free) <= chi2(design) on the common frozen whitening: the free-yield model contains the design one.

usage: python -B kdelta.py        (writes kdelta.json)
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

MODEL_J = os.environ.get("KD_MODEL", "ktheta_v5_J_jpg2full_full.json")
RES = ("Z", "J")
OUT = "kdelta.json"
KF = None
KJ = None
FREE = 1.0e9
VARIANTS = (("design", {"Z": 0.20, "J": 0.30}), ("five", {"Z": 0.05, "J": 0.05}),
            ("free", {"Z": FREE, "J": FREE}))


def r_of(x, ctx, sd):
    out = []
    for res in RES:
        b = ctx[res]
        out.append(KF.residuals(KJ.block_par(x, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"],
                                b["N_m0"], b["C4"], sd[res]))
    return np.concatenate(out)


def jac_of(x, ctx, sd):
    nz = int(ctx["Z"]["nrow"])
    J = np.zeros((nz + int(ctx["J"]["nrow"]), 64))
    gc = {"Z": list(range(12)) + list(range(12, 32)), "J": list(range(12)) + list(range(32, 64))}
    for res in RES:
        b = ctx[res]
        Jb = KF._jac(KJ.block_par(x, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"], b["N_m0"],
                     b["C4"], sd[res])
        rows = slice(0, nz) if res == "Z" else slice(nz, nz + int(b["nrow"]))
        for local, glob in enumerate(gc[res]):
            J[rows, glob] = Jb[:, local]
    return J


def fit(x, ctx, sd, iters=60, tol=1e-2, label=""):
    hist = []
    for it in range(iters):
        r0 = r_of(x, ctx, sd)
        J = jac_of(x, ctx, sd)
        d, *_ = np.linalg.lstsq(J, -r0, rcond=None)
        cov = KF.scaled_cov(J.T @ J)
        step = float(np.max(np.abs(d) / np.sqrt(np.maximum(np.diag(cov), 1e-300))))
        x = x + d
        hist.append(float(r0 @ r0))
        print("%s iter %d chi2 %.3f max step %.5f sigma" % (label, it, hist[-1], step), flush=True)
        if step < tol:
            break
    r0 = r_of(x, ctx, sd)
    J = jac_of(x, ctx, sd)
    cov = KF.scaled_cov(J.T @ J)
    return {"x": x, "cov": cov, "chi2": float(r0 @ r0), "nrow": int(r0.size), "iters": it + 1,
            "hist": hist, "sig": np.sqrt(np.maximum(np.diag(cov), 1e-300))}


def delta_of(x, res):
    cells = KF.CELLS[res]
    per = {}
    i = 12
    for c in cells:
        per[c] = x[i:i + 4]
        i += 4
    Lr = sum(float(per[c][0]) for c in cells)
    S = json.load(open(os.path.join(HERE, "kjoint.json"), encoding="utf-8"))
    return per, Lr


def main():
    global KF, KJ
    z = json.load(open(os.path.join(HERE, "data_fit_floor_Z.json"), encoding="utf-8"))
    del z
    os.environ["KF_J_MODEL"] = MODEL_J
    import kfit as KF0
    KF = KF0
    import kjoint as KJ0
    KJ = KJ0
    KJ.KF = KF
    KF.MEAN_FLOOR["Z"] = KF.MEAN_FLOOR_MEASURED["Z"]
    KF.MEAN_FLOOR["J"] = KF.MEAN_FLOOR_MEASURED["J"]
    adopted = json.load(open(os.path.join(HERE, "kjoint.json"), encoding="utf-8"))
    x0 = np.array(adopted["par"], float)
    ctx = {r: KJ.setup(r) for r in RES}
    for res in RES:
        b = ctx[res]
        b["C4"] = KF.whiteners(KJ.block_par(x0, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"])
        b["nrow"] = KF.residuals(KJ.block_par(x0, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"],
                                 b["N_m0"], b["C4"], 0.2).size
    print("rows Z %d J %d" % (ctx["Z"]["nrow"], ctx["J"]["nrow"]), flush=True)
    out = {"model_J": MODEL_J, "variants": {}, "adopted_chi2": adopted["chi2_sol"]}
    fits = {}
    for name, sd in VARIANTS:
        print("== %s (Z %.3g, J %.3g)" % (name, sd["Z"], sd["J"]), flush=True)
        o = fit(x0.copy(), ctx, sd, label=name)
        fits[name] = o
        out["variants"][name] = {"sigma_delta": sd, "theta": o["x"][:12].tolist(),
                                 "sigma_theta": o["sig"][:12].tolist(), "chi2": o["chi2"], "nrow": o["nrow"],
                                 "iters": o["iters"], "hist": o["hist"],
                                 "par": o["x"].tolist()}
    sig_d = fits["design"]["sig"][:12]
    th_d = fits["design"]["x"][:12]
    for name in ("five", "free"):
        d = fits[name]["x"][:12] - th_d
        out["variants"][name]["shift"] = d.tolist()
        out["variants"][name]["shift_over_sigma"] = (d / sig_d).tolist()
        out["variants"][name]["max_shift_over_sigma"] = float(np.max(np.abs(d / sig_d)))
    out["sigma_at_design"] = sig_d.tolist()
    out["theta_design"] = th_d.tolist()
    out["names"] = KF.NAMES
    # delta_c at the design rows
    S = json.load(open(os.path.join(HERE, "kjoint.json"), encoding="utf-8"))
    del S
    dd = {}
    for res in RES:
        cells = KF.CELLS[res]
        xd = fits["design"]["x"]
        i = 12 if res == "Z" else 32
        per = {}
        for c in cells:
            per[c] = xd[i:i + 4]
            i += 4
        Lr = sum(float(per[c][0]) for c in cells)
        base, der, Ssum = KF.model(res)
        th = xd[:12]
        fw, mean, var, chg, M = KF.model_moments(th, res, base, der, Ssum)
        dd[res] = {}
        for c in cells:
            delta = float(per[c][0] / (Lr * M[c]) - 1.0)
            sd = 0.20 if res == "Z" else 0.30
            dd[res][str(c)] = {"N_m": float(per[c][0]), "M": float(M[c]), "delta": delta, "sigma_delta": sd,
                               "delta_over_sigma": delta / sd}
        out["delta_" + res] = dd[res]
    allrat = [abs(dd[res][str(c)]["delta_over_sigma"]) for res in RES for c in KF.CELLS[res]]
    out["delta_inside_one_prior"] = float(np.mean([r < 1.0 for r in allrat]))
    out["delta_abs_in_prior_max"] = float(np.max(allrat))
    json.dump(out, open(os.path.join(HERE, OUT), "w", encoding="utf-8"), indent=1)
    nm = out["names"]
    print("chi2 design %.1f five %.1f free %.1f" % (fits["design"]["chi2"], fits["five"]["chi2"],
                                                    fits["free"]["chi2"]), flush=True)
    for k in range(12):
        print("%-9s 5%% %+7.3f  free %+7.3f  sig %.4g" % (nm[k], out["variants"]["five"]["shift_over_sigma"][k],
                                                          out["variants"]["free"]["shift_over_sigma"][k],
                                                          sig_d[k]), flush=True)
    print("max |shift|/sigma five %.3f free %.3f" % (out["variants"]["five"]["max_shift_over_sigma"],
                                                     out["variants"]["free"]["max_shift_over_sigma"]), flush=True)
    print("delta inside one prior %.2f worst %.2f" % (out["delta_inside_one_prior"], out["delta_abs_in_prior_max"]),
          flush=True)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
