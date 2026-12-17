# -*- coding: utf-8 -*-
"""The J/psi information share computed inside the joint fit (Ziqing, 2026-12-02: "误差能不能 J/psi 和 Z 联合计算").

kshare2.py took share_J = 1 - sigma_joint^2 / sigma_Zonly^2 from two different fits: the joint one (which then
carried the prior twice) and a Z-only refit (prior once).  A parameter the data say nothing about came out at
1 - 1/2 = 0.5 exactly, and four entries of the roster sat at 0.51 to 0.52.

Here both errors come from one Jacobian, at the one-prior joint solution (kbase1.json), with the same metric:

    sigma_joint   all 560 rows, all 64 columns;
    sigma_Z       the Z block's rows (its control, window, tail, yield rows and the twelve prior rows), the
                  theta and Z columns: what is known without J/psi;
    sigma_J       the J/psi block's rows plus the twelve prior rows, the theta and J/psi columns: without Z.

    share_J = 1 - sigma_joint^2 / sigma_Z^2          share_Z = 1 - sigma_joint^2 / sigma_J^2

The two shares need not add to one: these are marginal errors, and the prior holds part of each.

Known answers, written before the run:
  K0  sigma_joint equals kbase1.json's sigma to 1e-9 relative;
  K1  a parameter held by the prior alone has share_J = share_Z = 0: checked on a made-up 3-parameter linear
      problem (rows of Z and of J that do not touch the third parameter, one prior row each);
  K2  the same recipe at kbase.json's point with the prior in both blocks, taking sigma_Z from the Z block
      with ITS prior rows and sigma_joint with both, reproduces the artefact: eps_g0 and eps_g1 within 0.03 of
      0.5 (kshare2.json has 0.516 and 0.511).
Predictions:
  P1  share_J > 0.5 for exactly a_g0, kappa_g0, c_g0, a_g1, kappa_g1 (the algebra of 2026-11-30); 0.8;
  P2  share_J < 0.10 for both eps; 0.9;
  P3  with sigma_Z read from kshare2.json's Z-only REFIT instead (one prior, its own solution), every share
      is within 0.05 of the same-point value; 0.7.

usage: python -B kshare3.py   (writes kshare3.json)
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

KF = KB.KF
NAMES = list(KF.NAMES)
PRIOR = np.array(KF.PRIOR, float)


def sig12(J, rows, cols):
    A = J[np.ix_(rows, cols)]
    return np.sqrt(np.diag(KF.scaled_cov(A.T @ A))[:12])


def shares(x, x_pass1, freeze_at, prior_once):
    ctx = {r: KB.setup(r) for r in KB.RES}
    ctx["prior_once"] = prior_once
    ctx["sd"] = None
    ctx["sd"] = KB.sd_of(x_pass1, ctx)
    KB.refreeze(freeze_at, ctx)
    J = KB.jac_of(x, ctx)
    nz = sum(r["dc"].size + 5 for r in ctx["Z"]["recs"]) + 12 + len(KF.CELLS["Z"])
    rz = np.arange(nz)
    rj = np.arange(nz, J.shape[0])
    pz = np.arange(nz - len(KF.CELLS["Z"]) - 12, nz - len(KF.CELLS["Z"]))     # the Z block's twelve prior rows
    cz = np.arange(0, 32)
    cj = np.concatenate([np.arange(12), np.arange(32, 64)])
    s_joint = sig12(J, np.arange(J.shape[0]), np.arange(64))
    s_z = sig12(J, rz, cz)
    # J/psi alone: its block; when the block has no prior rows of its own, borrow the twelve from the Z block
    s_j = sig12(J, rj if not prior_once else np.concatenate([rj, pz]), cj)
    return s_joint, s_z, s_j


def toy_known_answer():
    """Three parameters; Z rows see p0, J rows see p1, nobody sees p2; one prior row each."""
    rng = np.random.default_rng(1)
    Z = np.zeros((5, 3)); Z[:, 0] = rng.normal(size=5) * 3
    Jr = np.zeros((7, 3)); Jr[:, 1] = rng.normal(size=7) * 3
    P = np.eye(3)
    inv = lambda M: np.sqrt(np.diag(np.linalg.inv(M.T @ M)))
    s_all, s_z, s_j = inv(np.vstack([Z, Jr, P])), inv(np.vstack([Z, P])), inv(np.vstack([Jr, P]))
    return (1 - s_all ** 2 / s_z ** 2), (1 - s_all ** 2 / s_j ** 2)


def main():
    b1 = json.load(open(os.path.join(HERE, "kbase1.json"), encoding="utf-8"))
    b2 = json.load(open(os.path.join(HERE, "kbase.json"), encoding="utf-8"))
    k2 = json.load(open(os.path.join(HERE, "kshare2.json"), encoding="utf-8"))
    tj, tz = toy_known_answer()
    print("K1 toy: share_J %s  share_Z %s  (third parameter must be 0, 0)"
          % (np.round(tj, 6).tolist(), np.round(tz, 6).tolist()), flush=True)

    x, x1, x0 = np.array(b1["par"]), np.array(b1["par_pass1"]), np.array(b1["par_start"])
    s_joint, s_z, s_j = shares(x, x1, x0, True)
    k0 = float(np.max(np.abs(s_joint / np.array(b1["sigma"][:12]) - 1)))
    print("K0 sigma_joint vs kbase1.json: max relative %.2e" % k0, flush=True)

    xo, xo1 = np.array(b2["par"]), np.array(b2["par_pass1"])
    so_joint, so_z, _ = shares(xo, xo1, np.array(b2["par_start"]), False)
    art = 1 - so_joint ** 2 / so_z ** 2
    old = np.array([r["share_J"] for r in k2["rows"]])
    print("K2 two copies, same point: share_J " + " ".join("%.3f" % v for v in art), flush=True)
    print("   kshare2.json (two fits):        " + " ".join("%.3f" % v for v in old), flush=True)

    sh_j, sh_z = 1 - s_joint ** 2 / s_z ** 2, 1 - s_joint ** 2 / s_j ** 2
    s_zrefit = np.array([r["sigma_zonly"] for r in k2["rows"]])
    sh_j_refit = 1 - s_joint ** 2 / s_zrefit ** 2
    print("\n%-9s %10s %10s %10s | %8s %8s | %8s %9s  %s" % ("name", "s_joint", "s_Z", "s_J", "share_J", "share_Z",
                                                             "old", "J(refit)", "in the list"), flush=True)
    for k in range(12):
        print("%-9s %10.3e %10.3e %10.3e | %8.3f %8.3f | %8.3f %9.3f  %s"
              % (NAMES[k], s_joint[k], s_z[k], s_j[k], sh_j[k], sh_z[k], old[k], sh_j_refit[k],
                 "yes" if sh_j[k] > 0.5 else ""), flush=True)
    roster = [NAMES[k] for k in range(12) if sh_j[k] > 0.5]
    roster_refit = [NAMES[k] for k in range(12) if sh_j_refit[k] > 0.5]
    print("\nroster (same point): %s" % roster, flush=True)
    print("roster (Z-only refit for sigma_Z): %s" % roster_refit, flush=True)
    print("P3 max |same point - refit| %.3f" % np.abs(sh_j - sh_j_refit).max(), flush=True)
    margin = sorted((abs(sh_j[k] - 0.5), NAMES[k], float(sh_j[k])) for k in range(12))[:3]
    print("closest to the 0.5 line: " + ", ".join("%s %.3f" % (n, v) for _, n, v in margin), flush=True)
    out = {"names": NAMES, "sigma_joint": s_joint.tolist(), "sigma_Z": s_z.tolist(), "sigma_J": s_j.tolist(),
           "share_J": sh_j.tolist(), "share_Z": sh_z.tolist(), "roster": roster,
           "share_J_with_refit_sigma_Z": sh_j_refit.tolist(), "roster_with_refit_sigma_Z": roster_refit,
           "kshare2_share_J": old.tolist(), "kshare2_in": k2["in"],
           "two_copies_same_point_share_J": art.tolist(),
           "known_answers": {"K0": k0, "K1_share_J": tj.tolist(), "K1_share_Z": tz.tolist()},
           "note": "one Jacobian at kbase1.json's solution; prior once; sigma_Z = Z rows + prior, sigma_J = "
                   "J/psi rows + prior; shares are of marginal errors and need not add to one"}
    json.dump(out, open(os.path.join(HERE, "kshare3.json"), "w", encoding="utf-8"), indent=1)
    print("wrote kshare3.json", flush=True)


if __name__ == "__main__":
    main()
