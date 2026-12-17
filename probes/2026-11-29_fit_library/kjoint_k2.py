# -*- coding: utf-8 -*-
"""The joint fit with a quadratic background shape: how large is the background-shape systematic
once the twelve parameters are shared.

kfit_k2.py freed (k0, k1, k2) per cell one resonance at a time: chi2_sol fell 440.209 -> 401.001 in
J/psi and 169.670 -> 155.516 in Z, and the twelve parameters moved by up to 1.20 sigma0 (a_g0), 1.10
(kappa_g1 in J/psi, +0.63 in Z, opposite signs).  kjoint.py fitted the shared twelve parameters with
the linear shape and found chi2_sol 615.971 on 508 rows (the two per-resonance chi2's sum to 609.879);
its solution is not the inverse-variance average (up to 1.44 sigma from the J/psi-only one).

What the systematic table still cannot say is how much of the shape effect survives when the twelve
parameters are pulled by both resonances at once -- the per-resonance rows 1.20/1.10/0.61/0.63 may
partly cancel through the shared parameters.  This script fits [theta (12), Z per-cell blocks
(5 x 5), J/psi per-cell blocks (8 x 5)] = 77 parameters, each resonance keeping its own (k0, k1, k2)
and its whitening frozen at its adopted solution, and reports the joint shifts in units of the joint
sigma.

Predictions, written before the run.
  K1  the joint quadratic chi2_sol equals the sum of the two per-resonance quadratic chi2's to within
      1.0 (401.001 + 155.516 = 556.517), as the linear joint one did to 6.09 (0.7).
  K2  every joint shift is at most 1.2 sigma; kappa_g0 moves by at most 1.0 sigma although the two
      per-resonance shifts are -0.61 and +0.36 (0.6).
  K3  the two kappas' joint shifts are smaller in magnitude than either per-resonance shift, because
      J/psi and Z pull kappa_g1 the opposite way (-1.10, +0.63) (0.5).

usage: python -B kjoint_k2.py    (GPU; writes kjoint_k2.json)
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
RES = ("Z", "J")
OFF = {"Z": 12, "J": 37}          # Z occupies columns 12..36, J/psi 37..76
NCELL = {"Z": 5, "J": 8}
NPAR = 77
OUT = "kjoint_k2.json"


def setup(res):
    recs = KF.layer_arrays()[res]
    base, der, S = KF.model(res)
    data = KF.data_four(res)
    for c, r in zip(KF.CELLS[res], recs):
        data[c]["dc"] = r["dc"]
    N_m0 = {c: float(r["fit"]["N_m"]) for c, r in zip(KF.CELLS[res], recs)}
    return {"recs": recs, "data": data, "base": base, "der": der, "S": S, "N_m0": N_m0}


def block_par(x, res):
    i = OFFSET[res]
    return np.concatenate([x[:12], x[i:i + 5 * NCELL[res]]])


def local_steps(par, res):
    st = np.zeros(par.size)
    st[:12] = 1e-3 * KF.PRIOR
    i = 12
    for c in KF.CELLS[res]:
        st[i] = 1e-4 * max(abs(par[i]), 1.0)
        st[i + 1] = 1e-4 * max(abs(par[i + 1]), 1.0)
        st[i + 2] = 1e-4 * max(abs(par[i + 2]), 1e-3)
        st[i + 3] = 1e-4 * max(abs(par[i + 3]), 1e-4)
        st[i + 4] = 1e-4 * max(abs(par[i + 4]), 1e-3)
        i += 5
    return st


def local_res(par, res, b):
    return K5.residuals5(par, res, b["recs"], b["data"], b["base"], b["der"], b["S"], b["N_m0"], b["C4"])


def local_jac(par, res, b):
    st = local_steps(par, res)
    r0 = local_res(par, res, b)
    J = np.zeros((r0.size, par.size))
    for j in range(par.size):
        pp, pm = par.copy(), par.copy()
        pp[j] += st[j]
        pm[j] -= st[j]
        J[:, j] = (local_res(pp, res, b) - local_res(pm, res, b)) / (2 * st[j])
    return J


def r_of(x, ctx):
    return np.concatenate([local_res(block_par(x, r), r, ctx[r]) for r in RES])


def jac_of(x, ctx):
    nz = int(ctx["Z"]["nrow"])
    J = np.zeros((nz + int(ctx["J"]["nrow"]), NPAR))
    cols = {"Z": list(range(12)) + list(range(OFFSET["Z"], OFFSET["Z"] + 5 * NCELL["Z"])),
            "J": list(range(12)) + list(range(OFFSET["J"], OFFSET["J"] + 5 * NCELL["J"]))}
    for r in RES:
        b = ctx[r]
        Jb = local_jac(block_par(x, r), r, b)
        rows = slice(0, nz) if r == "Z" else slice(nz, nz + int(b["nrow"]))
        for local, glob in enumerate(cols[r]):
            J[rows, glob] = Jb[:, local]
    return J


def per_res_chi2(x, ctx):
    out = {}
    for r in RES:
        rr = local_res(block_par(x, r), r, ctx[r])
        out[r] = float(rr @ rr)
    return out


def main():
    global KF, K5, OFFSET
    OFFSET = OFF
    j = json.load(open(os.path.join(HERE, "data_fit_floor_J_jpg2full.json"), encoding="utf-8"))
    os.environ["KF_J_MODEL"] = MODEL_J
    import kfit as KF0
    KF = KF0
    import kfit_k2 as K5m
    K5 = K5m
    KF.MEAN_FLOOR["Z"] = KF.MEAN_FLOOR_MEASURED["Z"]
    KF.MEAN_FLOOR["J"] = KF.MEAN_FLOOR_MEASURED["J"]
    z = json.load(open(os.path.join(HERE, "data_fit_floor_Z.json"), encoding="utf-8"))
    lin = json.load(open(os.path.join(HERE, "kjoint.json"), encoding="utf-8"))
    quad = json.load(open(os.path.join(HERE, "ksyst_k2.json"), encoding="utf-8"))
    ctx = {r: setup(r) for r in RES}
    K5.KF_tuple = (KF, __import__("bg_like"), __import__("bg_joint"))
    # start from the linear joint solution, with each per-cell block rebuilt from the linear adopted
    # solution and k2 = 0
    x = np.zeros(NPAR)
    x[:12] = lin["par"][:12]
    for r, src in (("Z", z), ("J", j)):
        i4, i5 = 12, OFFSET[r]
        for c in KF.CELLS[r]:
            x[i5:i5 + 4] = src["par"][i4:i4 + 4]
            x[i5 + 4] = 0.0
            i4 += 4
            i5 += 5
    for r in RES:
        b = ctx[r]
        b["C4"] = K5.whiteners5(block_par(x, r), r, b["recs"], b["data"], b["base"], b["der"], b["S"])
        b["nrow"] = local_res(block_par(x, r), r, b).size
    print("rows Z %d J %d total %d params %d" % (ctx["Z"]["nrow"], ctx["J"]["nrow"],
                                                 ctx["Z"]["nrow"] + ctx["J"]["nrow"], NPAR), flush=True)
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
    for r in RES:
        b = ctx[r]
        b["C4"] = K5.whiteners5(block_par(x, r), r, b["recs"], b["data"], b["base"], b["der"], b["S"])
    r0 = r_of(x, ctx)
    J = jac_of(x, ctx)
    cov = KF.scaled_cov(J.T @ J)
    nrow = int(r0.size)
    chi2 = float(r0 @ r0)
    sig = np.sqrt(np.maximum(np.diag(cov), 1e-300))
    per = per_res_chi2(x, ctx)
    sig_lin = np.array(lin["sigma_theta"], float)
    shift_lin = (x[:12] - np.array(lin["par"][:12], float)) / np.maximum(sig_lin, 1e-30)
    # per-resonance quadratic shifts, averaged into one column for comparison
    sh = {}
    for r in RES:
        sh[r] = np.array(quad[r]["shift_over_sigma0"], float)
    print("joint quadratic chi2_sol %.3f ndf %d iters %d  (Z %.3f + J %.3f = %.3f)" %
          (chi2, nrow - NPAR, it + 1, per["Z"], per["J"], per["Z"] + per["J"]), flush=True)
    print("linear joint chi2_sol %.3f, sum of linear per-resonance %.3f" %
          (lin["chi2_sol"], lin["chi2_Z"] + lin["chi2_J"]), flush=True)
    print("%-9s %12s %11s %11s %9s %9s %10s" % ("param", "theta_quad", "sigma_joint", "shift/s_lin",
                                                "sJ(quad)", "sZ(quad)", "min(|sJ|,|sZ|)"), flush=True)
    smaller = 0
    for k in range(12):
        mn = min(abs(sh["J"][k]), abs(sh["Z"][k]))
        if abs(shift_lin[k]) <= mn:
            smaller += 1
        print("%-9s %12.6g %11.4g %+11.3f %+9.2f %+9.2f %10.2f" %
              (KF.NAMES[k], x[k], sig[k], shift_lin[k], sh["J"][k], sh["Z"][k], mn), flush=True)
    print("joint shift no larger than the smaller per-resonance one: %d of 12" % smaller, flush=True)
    inj = lin["injection_list"]
    print("injection parameters' joint shifts: " +
          ", ".join("%s %+0.2f" % (k, shift_lin[KF.NAMES.index(k)]) for k in inj), flush=True)
    out = {"model_J": MODEL_J, "names": KF.NAMES, "par": x.tolist(), "sigma": sig.tolist(),
           "cov": cov.tolist(), "theta_quad": x[:12].tolist(), "sigma_theta": sig[:12].tolist(),
           "theta_linear_joint": lin["par"][:12], "sigma_theta_linear_joint": sig_lin.tolist(),
           "shift_over_sigma_linear": shift_lin.tolist(),
           "shift_over_sigma_quad_per_res": {"Z": sh["Z"].tolist(), "J": sh["J"].tolist()},
           "chi2_sol": chi2, "ndf": nrow - NPAR, "nrow": nrow, "iters": it + 1, "hist": hist,
           "chi2_per_res": per, "chi2_linear_joint": lin["chi2_sol"],
           "chi2_linear_per_res_sum": lin["chi2_Z"] + lin["chi2_J"],
           "chi2_quad_per_res_sum": quad["Z"]["chi2_quad"] + quad["J"]["chi2_quad"],
           "injection_list": inj, "n_shift_smaller_than_per_res": smaller,
           "predictions": {"K1": "chi2 = 556.517 +- 1.0", "K2": "|shift| <= 1.2 sigma, kappa_g0 <= 1.0",
                           "K3": "both kappas' |shift| below min(|per-res Z|, |per-res J|)"}}
    json.dump(out, open(os.path.join(HERE, OUT), "w", encoding="utf-8"), indent=1)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
