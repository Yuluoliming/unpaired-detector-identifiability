# -*- coding: utf-8 -*-
"""The joint fit of Z and J/psi on one set of twelve parameters, and the injection list it implies.

The data stage shares the twelve parameters between the resonances (design 2a).  kfit.py fits one resonance at a
time, so the shared-information question -- which parameters does J/psi supply more than half the information for,
the rule frozen in 6.7 -- has never been computed.  Two things here:

  (1) a joint Gauss-Newton fit of [theta (12), Z per-cell blocks (20), J/psi per-cell blocks (32)], each resonance
      carrying its own whitening frozen at its adopted solution;
  (2) the information share of J/psi per parameter, share = 1 - sigma_joint**2 / sigma_Zonly**2.

Predictions, written before the run:
  J1  the joint chi2_sol is the sum of the two per-resonance ones to within 0.5 (440.209 + 169.670).
  J2  every joint sigma is at most the smaller of the two per-resonance sigmas, and for at least nine of the
      twelve it equals 1/sqrt(1/sZ**2 + 1/sJ**2) to within 25 per cent (0.7).
  J3  the injection list (share >= 0.5) has four to seven entries and contains both kappas and both a (0.7).
  J4  the joint theta lies between the two per-resonance solutions for at least nine parameters (0.6).

usage: python -B kjoint.py    (GPU; writes kjoint.json)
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

MODEL_J = os.environ.get("KJ_MODEL", "ktheta_v5_J_jpg2full_full.json")
FIT_Z = "data_fit_floor_Z.json"
FIT_J = "data_fit_floor_J_jpg2full.json"
RES = ("Z", "J")
OUT = "kjoint.json"
KF = None
SL = {"Z": list(range(12, 32)), "J": list(range(32, 64))}


def setup(res):
    recs = KF.layer_arrays()[res]
    base, der, S = KF.model(res)
    data = KF.data_four(res)
    for c, r in zip(KF.CELLS[res], recs):
        data[c]["dc"] = r["dc"]
    N_m0 = {c: float(r["fit"]["N_m"]) for c, r in zip(KF.CELLS[res], recs)}
    return {"recs": recs, "data": data, "base": base, "der": der, "S": S, "N_m0": N_m0}


def block_par(x, res):
    return np.concatenate([x[:12], x[SL[res]]])


def r_of(x, ctx):
    out = []
    for res in RES:
        b = ctx[res]
        out.append(KF.residuals(block_par(x, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"],
                                b["N_m0"], b["C4"], ctx["sig_delta"]))
    return np.concatenate(out)


def jac_of(x, ctx):
    nz = int(ctx["Z"]["nrow"])
    J = np.zeros((nz + int(ctx["J"]["nrow"]), 64))
    gc = {"Z": list(range(12)) + list(range(12, 32)), "J": list(range(12)) + list(range(32, 64))}
    for res in RES:
        b = ctx[res]
        Jb = KF._jac(block_par(x, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"], b["N_m0"],
                     b["C4"], ctx["sig_delta"])
        rows = slice(0, nz) if res == "Z" else slice(nz, nz + int(b["nrow"]))
        for local, glob in enumerate(gc[res]):
            J[rows, glob] = Jb[:, local]
    return J


def main():
    global KF
    z = json.load(open(os.path.join(HERE, FIT_Z), encoding="utf-8"))
    os.environ["KF_J_MODEL"] = MODEL_J
    import kfit as KF0
    KF = KF0
    KF.MEAN_FLOOR["Z"] = KF.MEAN_FLOOR_MEASURED["Z"]
    KF.MEAN_FLOOR["J"] = KF.MEAN_FLOOR_MEASURED["J"]
    j = json.load(open(os.path.join(HERE, FIT_J), encoding="utf-8"))
    ctx = {r: setup(r) for r in RES}
    ctx["sig_delta"] = None
    sz = np.sqrt(np.diag(np.array(z["cov_sol"], float)))[:12]
    sj = np.sqrt(np.diag(np.array(j["cov_sol"], float)))[:12]
    w = 1.0 / sz ** 2 + 1.0 / sj ** 2
    x = np.concatenate([(np.array(z["par"][:12]) / sz ** 2 + np.array(j["par"][:12]) / sj ** 2) / w,
                        np.array(z["par"][12:], float), np.array(j["par"][12:], float)])
    for res in RES:
        b = ctx[res]
        b["C4"] = KF.whiteners(block_par(x, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"])
        b["nrow"] = KF.residuals(block_par(x, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"],
                                 b["N_m0"], b["C4"], None).size
    hist = []
    it = 0
    for it in range(40):
        r0 = r_of(x, ctx)
        J = jac_of(x, ctx)
        d, *_ = np.linalg.lstsq(J, -r0, rcond=None)
        cov = KF.scaled_cov(J.T @ J)
        x = x + d
        hist.append(float(r0 @ r0))
        mv = float(np.max(np.abs(d) / np.sqrt(np.maximum(np.diag(cov), 1e-300))))
        print("iter %d chi2 %.3f max step %.5f sigma" % (it, hist[-1], mv), flush=True)
        if mv < 1e-2:
            break
    for res in RES:
        b = ctx[res]
        b["C4"] = KF.whiteners(block_par(x, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"])
    r0 = r_of(x, ctx)
    J = jac_of(x, ctx)
    nz = int(ctx["Z"]["nrow"])
    cov = KF.scaled_cov(J.T @ J)
    chi2 = float(r0 @ r0)
    nrow = int(r0.size)
    sig = np.sqrt(np.maximum(np.diag(cov), 1e-300))
    Jz = J.copy()
    Jz[nz:, :] = 0.0
    Jj = J.copy()
    Jj[:nz, :] = 0.0
    Vz = KF.scaled_cov(Jz[:, :32].T @ Jz[:, :32])
    jc = list(range(12)) + list(range(32, 64))
    Vj = KF.scaled_cov(Jj[:, jc].T @ Jj[:, jc])
    sz_only = np.sqrt(np.maximum(np.diag(Vz)[:12], 1e-300))
    sj_only = np.sqrt(np.maximum(np.diag(Vj)[:12], 1e-300))
    share = 1.0 - (sig[:12] ** 2) / (sz_only ** 2)
    naive = 1.0 / np.sqrt(1.0 / sz_only ** 2 + 1.0 / sj_only ** 2)
    ratio_naive = sig[:12] / naive
    names = KF.NAMES
    print("joint chi2_sol %.3f ndf %d iters %d" % (chi2, nrow - 64, it + 1), flush=True)
    for k in range(12):
        print("%-9s sigma %.5g  Zonly %.5g  Jonly %.5g  shareJ %.3f  naive ratio %.3f"
              % (names[k], sig[k], sz_only[k], sj_only[k], share[k], ratio_naive[k]), flush=True)
    lst = [names[k] for k in range(12) if share[k] >= 0.5]
    print("injection list:", lst, flush=True)
    between = [names[k] for k in range(12)
               if min(z["par"][k], j["par"][k]) <= x[k] <= max(z["par"][k], j["par"][k])]
    print("theta between the two solutions: %d of 12" % len(between), flush=True)
    print("sum of the two per-resonance chi2_sol %.3f" % (z["chi2_sol"] + j["chi2_sol"]), flush=True)
    out = {"model_J": MODEL_J, "fit_Z": FIT_Z, "fit_J": FIT_J, "names": names, "par": x.tolist(),
           "sigma": sig.tolist(), "cov": cov.tolist(), "theta_joint": x[:12].tolist(),
           "sigma_theta": sig[:12].tolist(), "theta_Z": z["par"][:12], "theta_J": j["par"][:12],
           "sigma_Zonly": sz_only.tolist(), "sigma_Jonly": sj_only.tolist(), "share_J": share.tolist(),
           "sigma_naive": naive.tolist(), "ratio_naive": ratio_naive.tolist(), "chi2_sol": chi2,
           "chi2_Z": z["chi2_sol"], "chi2_J": j["chi2_sol"], "nrow": nrow, "ndf": nrow - 64,
           "iters": it + 1, "hist": hist, "injection_list": lst, "theta_between": between,
           "note": "share_J = 1 - sigma_joint**2/sigma_Zonly**2 at the joint solution is the frozen 6.7 rule"}
    json.dump(out, open(os.path.join(HERE, OUT), "w", encoding="utf-8"), indent=1)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
