# -*- coding: utf-8 -*-
"""The joint fit with the response freed per resonance: does sharing {a, c, d} cost anything?

Design 2a (2026-11-29, Ziqing) fixes the joint likelihood -- twelve physics parameters shared by the two
resonances, one free yield per cell -- and adds one diagnostic: free {a, c, d} per class and see whether
relaxing the sharing moves any of the twelve by more than 0.3 sigma.  This script is that diagnostic.

x layout: [ theta_Z (12), theta_J's freed slots, Z per-cell blocks (20), J per-cell blocks (32) ]
The freed slots default to {a_g0, c_g0, d_g0, a_g1, c_g1, d_g1} = slots 0, 2, 4, 6, 8, 10; the other
six (both kappas, both s, both eps) stay tied.  KCL_SLOTS=none ties everything (must reproduce kjoint),
KCL_SLOTS=all frees all twelve (must reproduce the two per-resonance fits).

Predictions, written before the run:
  C1  freeing {a, c, d} recovers 20 to 60 per cent of the 6.09 chi2 that sharing costs (the shared fit
      reads 615.971 against a sum of 609.879), i.e. the split chi2 lands between 612.5 and 615.0.
  C2  no parameter of the twelve moves by more than 0.3 sigma against the shared fit, so the diagnostic
      does not add a systematic row.
  C3  the tied six (both kappas, both s, both eps) move by less than 0.1 sigma.
  C4  at least one of the six freed parameters shows a class difference |Z - J| over its own error > 1.

Known answers, written before the run:
  K1  KCL_SLOTS=none reproduces kjoint.json: chi2 615.971 and all twelve theta equal to within 1e-6 sigma.
  K2  KCL_SLOTS=all: the joint chi2 equals the sum of the two per-resonance fits, 609.879, to within 0.5,
      and each side equals kfit's own solution to within 0.01 sigma.

usage: python -B kclass.py            (GPU; writes kclass.json)
       KCL_SLOTS=none python -B kclass.py
       KCL_SLOTS=all  python -B kclass.py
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

MODEL_J = os.environ.get("KCL_MODEL", "ktheta_v5_J_jpg2full_full.json")
FIT_Z = "data_fit_floor_Z.json"
FIT_J = "data_fit_floor_J_jpg2full.json"
RES = ("Z", "J")
NBLK = {"Z": 20, "J": 32}

SLOTS = os.environ.get("KCL_SLOTS", "0,2,4,6,8,10").strip()
if SLOTS == "all":
    FREE = list(range(12))
elif SLOTS in ("none", ""):
    FREE = []
else:
    FREE = [int(t) for t in SLOTS.split(",") if t.strip()]
TIE = [k for k in range(12) if k not in FREE]
NF = len(FREE)

OFF = {"Z": 12 + NF, "J": 12 + NF + NBLK["Z"]}
NPAR = OFF["J"] + NBLK["J"]


def theta_of(x, res):
    """The twelve parameters as this resonance sees them: tied slots from x[:12], freed slots from x[12:12+NF]."""
    if not NF or res == "Z":
        return np.array(x[:12], dtype=float)
    t = np.array(x[:12], dtype=float)
    for i, k in enumerate(FREE):
        t[k] = x[12 + i]
    return t


def block_par(x, res):
    return np.concatenate([theta_of(x, res), np.array(x[OFF[res]:OFF[res] + NBLK[res]], dtype=float)])


def setup(res):
    recs = KF.layer_arrays()[res]
    base, der, S = KF.model(res)
    data = KF.data_four(res)
    for c, r in zip(KF.CELLS[res], recs):
        data[c]["dc"] = r["dc"]
    N_m0 = {c: float(r["fit"]["N_m"]) for c, r in zip(KF.CELLS[res], recs)}
    return {"recs": recs, "data": data, "base": base, "der": der, "S": S, "N_m0": N_m0}


def r_of(x, ctx):
    out = []
    for res in RES:
        b = ctx[res]
        out.append(KF.residuals(block_par(x, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"],
                                b["N_m0"], b["C4"], ctx["sig_delta"]))
    return np.concatenate(out)


def jac_of(x, ctx):
    nz = int(ctx["Z"]["nrow"])
    J = np.zeros((nz + int(ctx["J"]["nrow"]), NPAR))
    for res in RES:
        b = ctx[res]
        Jb = KF._jac(block_par(x, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"], b["N_m0"],
                     b["C4"], ctx["sig_delta"])
        rows = slice(0, nz) if res == "Z" else slice(nz, nz + int(b["nrow"]))
        J[rows, 0:12] = Jb[:, 0:12]
        if res == "J":
            for i, k in enumerate(FREE):
                J[rows, 12 + i] = Jb[:, k]
        J[rows, OFF[res]:OFF[res] + NBLK[res]] = Jb[:, 12:12 + NBLK[res]]
    return J


def freeze(x, ctx):
    for res in RES:
        b = ctx[res]
        b["C4"] = KF.whiteners(block_par(x, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"])
        b["nrow"] = KF.residuals(block_par(x, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"],
                                 b["N_m0"], b["C4"], None).size


def fit(x, ctx, iters=40, tol=1e-2, tag=""):
    hist = []
    it = 0
    for it in range(iters):
        r0 = r_of(x, ctx)
        J = jac_of(x, ctx)
        d, *_ = np.linalg.lstsq(J, -r0, rcond=None)
        cov = KF.scaled_cov(J.T @ J)
        x = x + d
        hist.append(float(r0 @ r0))
        mv = float(np.max(np.abs(d) / np.sqrt(np.maximum(np.diag(cov), 1e-300))))
        print("%s iter %d chi2 %.3f max step %.5f sigma" % (tag, it, hist[-1], mv), flush=True)
        if mv < tol:
            break
    return x, hist, it + 1


def main():
    global KF
    z = json.load(open(os.path.join(HERE, FIT_Z), encoding="utf-8"))
    os.environ["KF_J_MODEL"] = MODEL_J
    import kfit as KF0
    KF = KF0
    KF.MEAN_FLOOR["Z"] = KF.MEAN_FLOOR_MEASURED["Z"]
    KF.MEAN_FLOOR["J"] = KF.MEAN_FLOOR_MEASURED["J"]
    j = json.load(open(os.path.join(HERE, FIT_J), encoding="utf-8"))
    kj = json.load(open(os.path.join(HERE, "kjoint.json"), encoding="utf-8"))
    ctx = {r: setup(r) for r in RES}
    ctx["sig_delta"] = None

    th = np.array(kj["theta_joint"], float)
    x = np.concatenate([th, th[FREE] if NF else np.zeros(0),
                        np.array(kj["par"][12:32], float), np.array(kj["par"][32:64], float)])
    freeze(x, ctx)
    C4_0 = {r: list(ctx[r]["C4"]) for r in RES}
    r0 = r_of(x, ctx)
    print("start chi2 %.6f (kjoint %.6f) max|r| %.3e" % (float(r0 @ r0), nj_chi2(kj), float(np.max(np.abs(r0)))),
          flush=True)
    x, hist, iters = fit(x, ctx, tag="fit")
    freeze(x, ctx)
    J = jac_of(x, ctx)
    r0 = r_of(x, ctx)
    cov = KF.scaled_cov(J.T @ J)
    sig = np.sqrt(np.maximum(np.diag(cov), 1e-300))
    chi2 = float(r0 @ r0)
    nz = int(ctx["Z"]["nrow"])
    chi2_Z = float(r0[:nz] @ r0[:nz])
    chi2_J = float(r0[nz:] @ r0[nz:])
    nrow = int(r0.size)
    # chi2 across two fits that each froze their own whitening is not comparable (the metric is part of the
    # likelihood here).  Read the split fit once more at the shared fit's whitening: that chi2 is comparable
    # to the shared one, so the difference is the real cost of the sharing assumption.
    C4_sol = {r: list(ctx[r]["C4"]) for r in RES}
    for r_ in RES:
        ctx[r_]["C4"] = C4_0[r_]
    rf = r_of(x, ctx)
    chi2_fix = float(rf @ rf)
    chi2_fix_Z = float(rf[:nz] @ rf[:nz])
    chi2_fix_J = float(rf[nz:] @ rf[nz:])
    for r_ in RES:
        ctx[r_]["C4"] = C4_sol[r_]

    tZ, tJ = theta_of(x, "Z"), theta_of(x, "J")
    # covariance of [theta_Z, theta_J]
    D = np.zeros((24, NPAR))
    D[0:12, 0:12] = np.eye(12)
    D[12:, 0:12] = np.eye(12)
    for i, k in enumerate(FREE):
        D[12 + k, :] = 0.0
        D[12 + k, 12 + i] = 1.0
    cov24 = D @ cov @ D.T
    dif = tZ - tJ
    sd_dif = np.sqrt(np.maximum(np.diag(cov24)[0:12] + np.diag(cov24)[12:24] - 2.0 * np.diag(cov24[0:12, 12:24]),
                                1e-300))
    z_dif = dif / sd_dif

    shared = th
    s_shared = np.array(kj["sigma_theta"], float)
    move = np.maximum(np.abs(tZ - shared), np.abs(tJ - shared)) / s_shared
    # Even if the two classes share one response, the split fit has more freedom, so its twelve scatter around the
    # shared solution by sqrt(sigma_split**2 - sigma_shared**2); that is the noise floor of any movement here.
    sZ = np.sqrt(np.maximum(np.diag(cov24)[0:12], 1e-300))
    sJ = np.sqrt(np.maximum(np.diag(cov24)[12:24], 1e-300))
    exp_noise = np.where(np.abs(tZ - shared) >= np.abs(tJ - shared), np.sqrt(np.maximum(sZ ** 2 - s_shared ** 2, 0.0)),
                         np.sqrt(np.maximum(sJ ** 2 - s_shared ** 2, 0.0))) / s_shared
    noise_ratio = move / np.maximum(exp_noise, 1e-300)
    names = KF.NAMES
    print("split chi2 %.3f ndf %d  (Z %.3f + J %.3f)  iters %d" % (chi2, nrow - NPAR, chi2_Z, chi2_J, iters),
          flush=True)
    print("shared %.3f  sum of per-resonance %.3f  freed slots %s" % (nj_chi2(kj), z["chi2_sol"] + j["chi2_sol"],
                                                                      [names[k] for k in FREE]), flush=True)
    for k in range(12):
        print("%-9s shared %.6g  Z %.6g  J %.6g  move %.3f sigma  diff %+.4g +/- %.2g (%.2f sigma)"
              % (names[k], shared[k], tZ[k], tJ[k], move[k], dif[k], sd_dif[k], z_dif[k]), flush=True)
    print("split chi2 at the shared whitening %.3f (Z %.3f + J %.3f) vs shared %.3f -> delta %.3f for %d freed"
          % (chi2_fix, chi2_fix_Z, chi2_fix_J, nj_chi2(kj), chi2_fix - nj_chi2(kj), NF), flush=True)
    print("movement over the noise floor: " + "  ".join("%s %.2f" % (names[k], noise_ratio[k]) for k in range(12)),
          flush=True)
    print("max move %.3f sigma (%s), largest noise ratio %.2f"
          % (float(np.max(move)), names[int(np.argmax(move))], float(np.max(noise_ratio))), flush=True)
    freed = [float(np.max(move[k])) for k in FREE] if NF else [0.0]
    print("freed six max move %.3f" % float(np.max(freed)) if NF else "no freed slots", flush=True)

    out = {"model_J": MODEL_J, "slots": SLOTS, "free": [names[k] for k in FREE], "names": names,
           "chi2_sol": chi2, "chi2_Z": chi2_Z, "chi2_J": chi2_J, "nrow": nrow, "npar": NPAR,
           "ndf": nrow - NPAR, "iters": iters, "hist": hist, "chi2_shared": nj_chi2(kj),
           "chi2_sum_single": z["chi2_sol"] + j["chi2_sol"], "theta_shared": shared.tolist(),
           "sigma_shared": s_shared.tolist(), "theta_Z": tZ.tolist(), "theta_J": tJ.tolist(),
           "sigma_Z": np.sqrt(np.maximum(np.diag(cov24)[0:12], 1e-300)).tolist(),
           "sigma_J": np.sqrt(np.maximum(np.diag(cov24)[12:24], 1e-300)).tolist(),
           "move_over_sigma": move.tolist(), "diff": dif.tolist(), "sigma_diff": sd_dif.tolist(),
           "chi2_fixedmetric": chi2_fix, "chi2_fixedmetric_Z": chi2_fix_Z, "chi2_fixedmetric_J": chi2_fix_J,
           "delta_chi2_fixedmetric": chi2_fix - nj_chi2(kj), "move_noise_floor": exp_noise.tolist(),
           "move_over_noise": noise_ratio.tolist(),
           "diff_over_sigma": z_dif.tolist(),
           "note": "move = max over the two classes of |theta_class - theta_shared| / sigma_shared; design 2a's "
                   "diagnostic threshold is 0.3"}
    tag = "" if SLOTS == "0,2,4,6,8,10" else ("_" + SLOTS.replace(",", ""))
    fn = "kclass%s.json" % tag
    json.dump(out, open(os.path.join(HERE, fn), "w", encoding="utf-8"), indent=1)
    print("wrote", fn, flush=True)


def nj_chi2(kj):
    return float(kj["chi2_sol"])


if __name__ == "__main__":
    main()
