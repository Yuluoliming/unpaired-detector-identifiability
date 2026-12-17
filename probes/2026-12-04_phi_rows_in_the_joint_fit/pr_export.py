# -*- coding: utf-8 -*-
"""The inputs of candidate B' (kbase4_Vzh_zc.json) written out as plain arrays (probe; CPU).

Label: probe; my check (Fable).  Numbers not to be quoted.
Why: the phi rows are put into the joint fit by a new, self-contained module (pr_like.py).  It must start from
exactly the inputs the stored fit used -- the layer's arrays per cell (control bins, window bins, the Z control
shares of the weighted model), the frozen control denominators with the template's dispersion, the solution -- and
it must not import the fit library's stack of wrappers (six layers that switch module globals).  This script is the
only place where that stack is imported: it configures it as B' was configured, freezes at B's solution, and writes
what the new module needs, together with the old residual vector per block as a reference.

Known answer (written before the first run, 2026-12-04):
  KX1  the old library, configured from the stored file and frozen at the stored solution, gives chi2 within 0.05
       of the stored 510.678 (the stored value is at the last cycle's whitening, one cycle of at most 1e-3 sigma
       away; 0.05 is my allowance for that, not a measured number).
Outcome of the first run (2026-12-04): KX1 FAILS as written, 524.998 against 510.678.  Every block agrees to the
printed digits except the two control blocks (Z 150.10 against 146.76, J/psi 301.54 against 290.55).  The reason is
mine: I had not read kbase1.two_pass closely.  The stored fit's control denominators are not taken at the solution;
they are taken at the solution of the first pass of each cycle, the pass whose denominators are the observed counts
(max(dc, 1) + k^2 sc, no dispersion), and that pass ends at other nuisances.  KX1 stays recorded as failed.
Written before the second run:
  KX1b  from the stored solution, one first pass (kbase.gn with no frozen denominators) and the denominators taken
        at its end: chi2 at the stored solution within 0.05 of the stored 510.678.
  The new module takes its control denominators at the point where it freezes everything else (at the fixed point:
  at the solution itself).  So the reference for it is not B' as stored but the same fit iterated with that
  convention ("B' self-consistent": freeze at x, denominators at x, Gauss-Newton, repeat until no theta moves by
  1e-3 of its error).  Prediction PX1 (0.8): no theta of it is further than 0.3 of its error from B'.
usage: python -B pr_export.py   (no arguments)   -> pr_inputs.npz, pr_inputs.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
TP = os.path.join(PROBES, "2026-12-04_twelve_parameters_under_the_rule")
sys.path.insert(0, TP)
sys.stdout.reconfigure(encoding="utf-8")
import fitv4 as F4  # noqa: E402

BPRIME = os.path.join(TP, "kbase4_Vzh_zc.json")
KF, KB, MC, RES = F4.KF, F4.KB, F4.MC, F4.RES


def main():
    blob = F4.configure_from(BPRIME)
    xs = np.array(blob["par"], float)
    sig_s = np.array(blob["sigma"], float)[:12]
    ctx = F4.new_context()
    F4.freeze(ctx, xs)
    ctx["sd"] = KB.sd_of(xs, ctx)
    chi2_at_solution = float(np.sum(F4.residuals(xs, ctx) ** 2))
    # KX1b: the stored convention (denominators at the end of a first pass)
    ctx["sd"] = None
    x1 = KB.gn(xs, ctx, tol=F4.K1.TOL)[0]
    ctx["sd"] = KB.sd_of(x1, ctx)
    chi2_stored_way = float(np.sum(F4.residuals(xs, ctx) ** 2))
    # B' self-consistent: everything frozen at the current point, repeat
    x, moves = xs.copy(), []
    for _ in range(12):
        F4.freeze(ctx, x)
        ctx["sd"] = KB.sd_of(x, ctx)
        xn = KB.gn(x, ctx, tol=F4.K1.TOL)[0]
        st = KB.stats(xn, ctx, False)
        moves.append(float(np.max(np.abs(xn[:12] - x[:12]) / st["sigma"][:12])))
        x = xn
        if moves[-1] < 1e-3:
            break
    F4.freeze(ctx, x)
    ctx["sd"] = KB.sd_of(x, ctx)
    st = KB.stats(x, ctx, False)
    r = st["r"]
    rows, nrow = F4.blocks(ctx)
    chi2 = float(r @ r)
    arr, meta = {"x": x, "x_stored": xs, "r_old": r, "prior": np.array(KF.PRIOR, float), "sigma_old": st["sigma"], "sigma_stored": np.array(blob["sigma"], float)}, {"cells": {}, "blocks": {}}
    meta["KX1"] = {"chi2_frozen_at_the_stored_solution": chi2_at_solution, "difference": chi2_at_solution - float(blob["chi2"]),
                   "pass": bool(abs(chi2_at_solution - float(blob["chi2"])) < 0.05)}
    meta["KX1b"] = {"chi2": chi2_stored_way, "difference": chi2_stored_way - float(blob["chi2"]), "pass": bool(abs(chi2_stored_way - float(blob["chi2"])) < 0.05)}
    mv = (x[:12] - xs[:12]) / sig_s
    meta["self_consistent"] = {"cycles": len(moves), "moves": moves, "theta_minus_stored_in_stored_errors": mv.tolist(),
                               "sigma_ratio": (st["sigma"][:12] / sig_s).tolist(), "PX1": bool(np.max(np.abs(mv)) < 0.3)}
    for k, v in rows.items():
        arr["rows__" + k.replace(" ", "_")] = np.asarray(v, dtype=np.int64)
        meta["blocks"][k] = [float(r[v] @ r[v]), len(v)]
    for res in RES:
        tag = "Z" if res == RES[0] else "J"
        b = ctx[res]
        theta, Lr, per = KF.unpack(KB.block_par(x, res), res)
        fw, mean, var, chg, M = KF.model_moments(theta, res, b["base"], b["der"], b["S"])
        cells = [int(c) for c in KF.CELLS[res]]
        meta["cells"][tag] = cells
        meta["sig_delta_" + tag] = float(KF.SIG_DELTA[res])
        meta["m_res_" + tag] = float(KF.MRES[res])
        for k, c in enumerate(cells):
            rec, dat = b["recs"][k], b["data"][c]
            p = "%s_%d_" % (tag, c)
            for key in ("xc", "dc", "fc", "sc", "xw", "dw", "sw"):
                arr[p + key] = np.asarray(rec[key], float)
            arr[p + "sd"] = np.asarray(ctx["sd"][res][k], float)
            arr[p + "num"] = np.array([b["N_m0"][c], b["S"][c], MC.RHO[id(rec)], dat["n_tot"], fw[c], mean[c], var[c], chg[c], M[c],
                                       dat["mom"][0], dat["mom"][1], dat["mom"][2]], float)
            arr[p + "nuis"] = np.asarray(per[c], float)
    meta["num_columns"] = ["N_m0", "S", "rho", "n_tot", "fw_old", "mean_old", "var_old", "charge_old", "M_share", "data_mean", "data_var", "data_charge"]
    meta.update({"source": BPRIME, "chi2_self_consistent": chi2, "chi2_stored": float(blob["chi2"]), "nrow": int(nrow),
                 "tail_sigma": float(KF.L.TAIL_SIGMA), "names": list(KF.NAMES), "configuration": blob["configuration"]})
    np.savez(os.path.join(HERE, "pr_inputs.npz"), **arr)
    json.dump(meta, open(os.path.join(HERE, "pr_inputs.json"), "w", encoding="utf-8"), indent=1)
    print("KX1  frozen at the stored solution %.4f, stored %.4f -> %s" % (chi2_at_solution, blob["chi2"], meta["KX1"]["pass"]))
    print("KX1b the stored convention         %.4f -> %s" % (chi2_stored_way, meta["KX1b"]["pass"]))
    print("self-consistent: %d cycles, moves %s, chi2 %.4f" % (len(moves), " ".join("%.4f" % m for m in moves), chi2))
    print("  theta - stored, in stored errors: " + " ".join("%+.3f" % v for v in mv) + "   PX1 %s" % meta["self_consistent"]["PX1"])
    print("blocks " + "  ".join("%s %.2f/%d" % (k, v[0], v[1]) for k, v in meta["blocks"].items()))


if __name__ == "__main__":
    main()
