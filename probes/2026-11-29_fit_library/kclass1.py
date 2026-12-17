# -*- coding: utf-8 -*-
"""Design 2a's diagnostic (kclass.py: {a, c, d} freed per resonance) with the prior counted once, 2026-12-02.

kclass.py concatenates the two resonance blocks, so a tied parameter carried its prior twice and a freed one
(one value per resonance) once per value.  The correct count is one prior row per fitted value: the Z block
keeps its twelve rows, the J/psi block keeps the rows of the freed slots only.  This wrapper masks the rows
and repeats kclass's fit; kclass.py and kclass.json are left as the two-copy record.

The shared reference is kbase1.json's pass-one solution (Neyman denominators, prior once), which is the fit
kclass's split is compared with, as kjoint.json was for kclass.py.

Known answers, written before the run:
  K1  KCL_SLOTS=none (everything tied) returns kbase1.json's pass-one point: chi2 612.0662 to 1e-3 and the
      twelve theta within 1e-3 sigma;
  K2  KCL_SLOTS=all (nothing tied, twelve prior rows in each block, i.e. two independent fits) gives the same
      chi2 as kclass.py's own "all" run, 609.839 at the shared whitening, to 0.05: with nothing tied the two
      prior counts are the same likelihood.
Predictions for the default slots (a, c, d freed):
  C1  delta chi2 at the shared whitening is 3.5 to 5.5 (4.894 with two copies);
  C2  the largest move is a_g0 or c_g0, 1.5 to 2.2 shared sigma (1.89 and 1.82 with two copies);
  C3  the tied six move by less than they did (kappa_g0 0.95, s_g1 0.53 with two copies), because a tied
      parameter is now held by one prior, not two... no: a weaker prior lets them move MORE.  Written: within
      30 per cent of the two-copy moves, either way.

usage: python -B kclass1.py           (writes kclass1.json)
       KCL_SLOTS=none python -B kclass1.py ; KCL_SLOTS=all python -B kclass1.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")

import kbase as KB
import kclass as KC

KF = KB.KF
KC.KF = KF
RES = KC.RES
NAMES = list(KF.NAMES)


def row_mask(ctx):
    """One prior row per fitted value: the J block keeps the prior rows of the freed slots only."""
    keep = []
    for res in RES:
        n, ncell = int(ctx[res]["nrow"]), len(KF.CELLS[res])
        m = np.ones(n, bool)
        if res == "J":
            p0 = n - ncell - 12
            for k in KC.TIE:
                m[p0 + k] = False
        keep.append(m)
    return np.concatenate(keep)


def fit(x, ctx, mask, iters=40, tol=1e-4):
    moves = []
    for _ in range(iters):
        r0 = KC.r_of(x, ctx)[mask]
        J = KC.jac_of(x, ctx)[mask]
        d = np.linalg.lstsq(J, -r0, rcond=None)[0]
        cov = KF.scaled_cov(J.T @ J)
        x = x + d
        moves.append(float(np.max(np.abs(d) / np.sqrt(np.maximum(np.diag(cov), 1e-300)))))
        if moves[-1] < tol:
            break
    return x, moves


def main():
    b1 = json.load(open(os.path.join(HERE, "kbase1.json"), encoding="utf-8"))
    old_name = {"0,2,4,6,8,10": "kclass.json", "all": "kclass_all.json"}.get(KC.SLOTS)
    old = json.load(open(os.path.join(HERE, old_name), encoding="utf-8")) if old_name and os.path.exists(
        os.path.join(HERE, old_name)) else None
    ctx = {r: KC.setup(r) for r in RES}
    ctx["sig_delta"] = None
    xs = np.array(b1["par_pass1"], float)          # the shared (tied) solution, Neyman, prior once
    th, s_sh = xs[:12], np.array(b1["sigma_pass1"], float)[:12]
    x = np.concatenate([th, th[KC.FREE] if KC.NF else np.zeros(0), xs[12:32], xs[32:64]])
    # kbase1 froze the window whiteners at kjoint.json's solution; do the same so the chi2 are comparable
    x0 = np.array(b1["par_start"], float)
    KC.freeze(np.concatenate([x0[:12], x0[:12][KC.FREE] if KC.NF else np.zeros(0), x0[12:32], x0[32:64]]), ctx)
    mask = row_mask(ctx)
    r0 = KC.r_of(x, ctx)[mask]
    chi2_start = float(r0 @ r0)
    print("slots %s: rows %d, start chi2 %.6f (kbase1 pass one %.6f)" % (KC.SLOTS, int(mask.sum()), chi2_start,
                                                                       b1["chi2_pass1"]), flush=True)
    x, moves = fit(x, ctx, mask)
    r = KC.r_of(x, ctx)[mask]
    J = KC.jac_of(x, ctx)[mask]
    cov = KF.scaled_cov(J.T @ J)
    chi2 = float(r @ r)
    tZ, tJ = KC.theta_of(x, "Z"), KC.theta_of(x, "J")
    D = np.zeros((24, KC.NPAR))
    D[0:12, 0:12] = np.eye(12)
    D[12:, 0:12] = np.eye(12)
    for i, k in enumerate(KC.FREE):
        D[12 + k, :] = 0.0
        D[12 + k, 12 + i] = 1.0
    c24 = D @ cov @ D.T
    sZ, sJ = np.sqrt(np.diag(c24)[:12]), np.sqrt(np.diag(c24)[12:])
    dif = tZ - tJ
    sd_dif = np.sqrt(np.maximum(sZ ** 2 + sJ ** 2 - 2 * np.diag(c24[:12, 12:]), 1e-300))
    move = np.maximum(np.abs(tZ - th), np.abs(tJ - th)) / s_sh
    floor = np.where(np.abs(tZ - th) >= np.abs(tJ - th), np.sqrt(np.maximum(sZ ** 2 - s_sh ** 2, 0.0)),
                     np.sqrt(np.maximum(sJ ** 2 - s_sh ** 2, 0.0))) / s_sh
    # Two readings of "what the sharing costs".  (i) chi2_start - chi2: both in the split likelihood (one prior
    # row per fitted value), the start being the tied point; the tied minimum of that likelihood is at or below
    # the start, so this is an upper bound of the nested difference.  (ii) the adopted shared fit's chi2 minus
    # the split fit's: not nested, the split likelihood carries NF more prior rows.
    gain_adopted = float(b1["chi2_pass1"]) - chi2
    print("chi2 gain: at most %.3f inside the split likelihood; %.3f against the adopted shared fit (which has "
          "%d fewer prior rows)" % (chi2_start - chi2, gain_adopted, KC.NF), flush=True)
    print("fit chi2 %.4f  delta %.4f for %d freed  iters %d  moves %s"
          % (chi2, chi2_start - chi2, KC.NF, len(moves), ["%.1e" % m for m in moves]), flush=True)
    for k in range(12):
        print("%-9s shared %+.5e  Z %+.5e  J %+.5e  move %.3f%s  Z-J %+.2f sigma"
              % (NAMES[k], th[k], tZ[k], tJ[k], move[k],
                 ("  (two copies %.3f)" % old["move_over_sigma"][k]) if old else "", dif[k] / sd_dif[k]), flush=True)
    out = {"slots": KC.SLOTS, "free": [NAMES[k] for k in KC.FREE], "names": NAMES, "prior_copies": 1,
           "nrow": int(mask.sum()), "npar": int(KC.NPAR), "chi2_shared": chi2_start, "chi2_sol": chi2,
           "delta_chi2": chi2_start - chi2, "moves": moves, "theta_shared": th.tolist(),
           "sigma_shared": s_sh.tolist(), "theta_Z": tZ.tolist(), "theta_J": tJ.tolist(),
           "sigma_Z": sZ.tolist(), "sigma_J": sJ.tolist(), "move_over_sigma": move.tolist(),
           "diff_over_sigma": (dif / sd_dif).tolist(),
           "chi2_fixedmetric": chi2, "delta_chi2_fixedmetric": chi2 - chi2_start,
           "delta_chi2_vs_adopted_shared": -gain_adopted, "chi2_adopted_shared": float(b1["chi2_pass1"]),
           "move_noise_floor": floor.tolist(), "move_over_noise": np.where(floor > 0, move / np.where(floor > 0, floor, 1.0), 0.0).tolist(),
           "two_copies_move_over_sigma": old["move_over_sigma"] if old else None,
           "note": "one prior row per fitted value; whiteners frozen at kjoint.json's solution throughout, so "
                   "delta_chi2 is at one metric; shared reference = kbase1.json pass one"}
    tag = "" if KC.SLOTS == "0,2,4,6,8,10" else ("_" + KC.SLOTS.replace(",", ""))
    json.dump(out, open(os.path.join(HERE, "kclass1%s.json" % tag), "w", encoding="utf-8"), indent=1)
    print("wrote kclass1%s.json" % tag, flush=True)


if __name__ == "__main__":
    main()
