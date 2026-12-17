# -*- coding: utf-8 -*-
"""The data-stage baseline under the two-pass control-bin denominator (Ziqing, 2026-11-29).

kmetric.py showed what the metric does to each resonance on its own: pass one (Neyman denominators, the count in
its own square root) leaves the stored solution in place, pass two (denominators frozen at the pass-one solution)
moves J/psi by chi2 440.23 -> 449.33, almost all of it kappa_g1 at +0.68 sigma, and Z by 169.67 -> 168.99 with
nothing above 0.22 sigma.  The twelve numbers of the data stage are quoted from the joint fit (kjoint.py), so the
production baseline has to be the joint fit run the same way:

    pass 1  the joint Gauss-Newton with Neyman denominators, whiteners frozen at the start;
    pass 2  the same fit with the denominators frozen at the pass-one solution;
    the errors come from the Jacobian at the pass-two solution, with the whiteners refrozen there (kjoint's rule).

Known answers, written before the run:
  K1  pass 1 reproduces kjoint.json: chi2_sol 615.971 to 0.2 and every theta to 0.05 sigma;
  K2  the pass-two chi2 is the sum of kmetric's two frozen-denominator chi2 (168.993 + 449.326) plus the same
      6.07 the shared twelve parameters cost under the Neyman metric (615.972 - 609.899), to 0.3;
  K3  the pass-two kappa_g1 is within 0.35 sigma of kmetric's J/psi value: the joint fit ties the two resonances
      through the twelve parameters, so the J/psi-only and the joint solutions differ at that level.

Predictions:
  P1  the joint pass-two chi2 is 8 to 11 above pass one;
  P2  kappa_g1 moves by +0.55 to +0.75 sigma, everything else by less than 0.3;
  P3  every quoted sigma changes by less than 2 per cent.

usage: python -B kbase.py   (writes kbase.json)
"""
import json
import os
import sys
import time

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

os.environ["KF_J_MODEL"] = "ktheta_v5_J_jpg2full_full.json"
import kfit as KF

KF.MEAN_FLOOR["Z"] = KF.MEAN_FLOOR_MEASURED["Z"]
KF.MEAN_FLOOR["J"] = KF.MEAN_FLOOR_MEASURED["J"]
RES = ("Z", "J")
SL = {"Z": list(range(12, 32)), "J": list(range(32, 64))}
GC = {"Z": list(range(12)) + list(range(12, 32)), "J": list(range(12)) + list(range(32, 64))}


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
    """ctx["prior_once"] (absent = False, the 2026-11-30 baseline) keeps the twelve prior rows in the Z block only."""
    out = []
    once = bool(ctx.get("prior_once", False))
    for res in RES:
        b = ctx[res]
        out.append(KF.residuals(block_par(x, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"],
                                b["N_m0"], b["C4"], None, ctx["sd"][res] if ctx["sd"] else None,
                                with_prior=(res == RES[0] or not once)))
    return np.concatenate(out)


def jac_of(x, ctx):
    st = np.zeros(x.size)
    st[:12] = 1e-3 * np.array(KF.PRIOR, float)
    i = 12
    for res in RES:
        bp = block_par(x, res)
        s = KF.steps_of(bp, res)[12:]
        st[SL[res]] = s
    J = np.zeros((r_of(x, ctx).size, x.size))
    for j in range(x.size):
        pp, pm = x.copy(), x.copy()
        pp[j] += st[j]
        pm[j] -= st[j]
        J[:, j] = (r_of(pp, ctx) - r_of(pm, ctx)) / (2 * st[j])
    return J


def refreeze(x, ctx):
    for res in RES:
        b = ctx[res]
        b["C4"] = KF.whiteners(block_par(x, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"])


def sd_of(x, ctx):
    out = {}
    for res in RES:
        b = ctx[res]
        theta, Lr, per = KF.unpack(block_par(x, res), res)
        lst = []
        for k, c in enumerate(KF.CELLS[res]):
            rec = b["recs"][k]
            N_m, N_c, k0, k1 = per[c]
            kv = k0 + k1 * rec["xc"]
            mu = np.clip(rec["fc"] * N_c + kv * rec["sc"], 0, None)
            lst.append(np.sqrt(np.maximum(mu, 1.0) + np.maximum(kv, 0.0) ** 2 * rec["sc"]))
        out[res] = lst
    return out


def gn(x0, ctx, iters=40, tol=1e-2):
    x = np.array(x0, float)
    hist, last, it = [], None, 0
    for it in range(iters):
        r0 = r_of(x, ctx)
        J = jac_of(x, ctx)
        d, *_ = np.linalg.lstsq(J, -r0, rcond=None)
        cov = KF.scaled_cov(J.T @ J)
        x = x + d
        hist.append(float(r0 @ r0))
        mv = float(np.max(np.abs(d) / np.sqrt(np.maximum(np.diag(cov), 1e-300))))
        last = mv
        if mv < tol:
            break
    rr = r_of(x, ctx)
    return x, hist, it + 1, last, float(rr @ rr)


def stats(x, ctx, refr=True):
    if refr:
        refreeze(x, ctx)
    r0 = r_of(x, ctx)
    J = jac_of(x, ctx)
    cov = KF.scaled_cov(J.T @ J)
    sig = np.sqrt(np.maximum(np.diag(cov), 1e-300))
    return {"chi2": float(r0 @ r0), "nrow": int(r0.size), "ndf": int(r0.size - x.size),
            "sigma": sig, "cov": cov, "r": r0, "J": J}


def main():
    t0 = time.time()
    kj = json.load(open(os.path.join(HERE, "kjoint.json"), encoding="utf-8"))
    x0 = np.array(kj["par"], float)
    ctx = {r: setup(r) for r in RES}
    ctx["sd"] = None
    refreeze(x0, ctx)
    nrow0 = {r: int(KF.residuals(block_par(x0, r), r, ctx[r]["recs"], ctx[r]["data"], ctx[r]["base"],
                                 ctx[r]["der"], ctx[r]["S"], ctx[r]["N_m0"], ctx[r]["C4"], None).size) for r in RES}
    s1 = stats(x0, ctx, False)
    print("start chi2 %.3f (kjoint %.3f)  ndf %d" % (s1["chi2"], kj["chi2_sol"], s1["ndf"]), flush=True)
    x1, h1, it1, mv1, c1 = gn(x0, ctx)
    st1 = stats(x1, ctx, False)
    th1 = x1[:12]
    d1 = (th1 - np.array(kj["par"][:12], float)) / np.array(kj["sigma_theta"], float)
    print("pass1 chi2 %.3f iters %d max step %.2e  max|dtheta| vs kjoint %.3f sigma (KA1)"
          % (st1["chi2"], it1, mv1, np.abs(d1).max()), flush=True)

    sd1 = sd_of(x1, ctx)
    ctx["sd"] = sd1
    x2, h2, it2, mv2, c2 = gn(x1, ctx)
    st2 = stats(x2, ctx, False)
    moves = (x2[:12] - x1[:12]) / st2["sigma"][:12]
    ratio = st2["sigma"][:12] / st1["sigma"][:12]
    kz = json.load(open(os.path.join(HERE, "kmetric.json"), encoding="utf-8"))["res"]
    print("pass2 chi2 %.3f iters %d  dchi2 %+.3f" % (st2["chi2"], it2, st2["chi2"] - st1["chi2"]), flush=True)
    share = 615.972 - 609.899
    print("K2 sum of kmetric frozen chi2 %.3f plus the sharing %.3f = %.3f, here %.3f (diff %+.3f)"
          % (kz["Z"]["chi2_fixed"] + kz["J"]["chi2_fixed"], share,
             kz["Z"]["chi2_fixed"] + kz["J"]["chi2_fixed"] + share, c2,
             c2 - (kz["Z"]["chi2_fixed"] + kz["J"]["chi2_fixed"] + share)), flush=True)
    print("sharing cost under each metric: Neyman %.3f, frozen %.3f"
          % (615.972 - 609.899, c2 - (kz["Z"]["chi2_fixed"] + kz["J"]["chi2_fixed"])), flush=True)
    print("K3 kappa_g1 here %.6e, kmetric J/psi %.6e, diff %.3f sigma"
          % (x2[7], kz["J"]["theta_fixed"][7],
             (x2[7] - kz["J"]["theta_fixed"][7]) / st2["sigma"][7]), flush=True)
    print("P3 max |sigma ratio - 1| %.4f" % np.abs(ratio - 1).max(), flush=True)
    for k, nm in enumerate(KF.NAMES):
        print("  %-9s %+.6e  move %+6.3f sigma  sigma ratio %.4f"
              % (nm, x2[k], moves[k], ratio[k]), flush=True)
    out = {"names": list(KF.NAMES), "chi2_pass1": st1["chi2"], "chi2_pass2": st2["chi2"],
           "chi2_fit_pass1": c1, "chi2_fit_pass2": c2,
           "chi2_frozen_sum": kz["Z"]["chi2_fixed"] + kz["J"]["chi2_fixed"],
           "ndf": st2["ndf"], "nrow": st2["nrow"], "iters": [int(it1), int(it2)],
           "theta_pass1": x1[:12].tolist(), "theta": x2[:12].tolist(),
           "sigma": st2["sigma"].tolist(), "sigma_pass1": st1["sigma"].tolist(),
           "cov": st2["cov"].tolist(), "par": x2.tolist(), "par_pass1": x1.tolist(), "par_start": x0.tolist(),
           "move_over_sigma": moves.tolist(), "sigma_ratio": ratio.tolist(),
           "delta_theta_vs_kjoint": d1.tolist(),
           "sd_frozen_mean": {r: [float(np.mean(v)) for v in sd1[r]] for r in RES},
           "chi2_kjoint": kj["chi2_sol"], "chi2_kmetric_sum": kz["Z"]["chi2_fixed"] + kz["J"]["chi2_fixed"],
           "nrow_pass1": nrow0, "hist_pass1": h1, "hist_pass2": h2,
           "note": "two-pass metric: pass 1 Neyman denominators, pass 2 frozen at the pass-one solution; errors "
                   "from the Jacobian at the pass-two solution; the window whiteners are frozen at the start, as kjoint does"}
    json.dump(out, open(os.path.join(HERE, "kbase.json"), "w", encoding="utf-8"), indent=1)
    print("wrote kbase.json  %.1f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
