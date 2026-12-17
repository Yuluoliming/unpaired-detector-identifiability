# -*- coding: utf-8 -*-
"""The J/psi fit with a free amplitude on the model's window mean (Ziqing, 2026-11-29: "try it once").

kwin_tail_scan.py scanned a fixed amplitude t: the model's window mean lowered by t * Delta_c, Delta_c the
per-cell difference of core-minus-wide means between data and model (2.5 to 6.8 MeV).  chi2 had its minimum at
t = 1.97 with a width of 0.47.  Here the amplitude is a parameter of the fit, next to the 44, so the errors of
the twelve carry it.  Nothing in kfit.py is changed: the amplitude enters as a shift of the data's window mean,
which with a frozen whitening is the same residual as the opposite shift of the model's.

Models (the 44 parameters are free in all of them):
  A   one amplitude t on the template Delta_c;
  B   one amplitude u on a flat template of 1 MeV in every cell (u is in MeV);
  C   two amplitudes: u on the flat template, p on Delta_c minus its mean;
  D   the mean floor lowered from 2.67 to 0.5 MeV (kfloor.py: the answer stops moving above 0.5), for the baseline
      and for A and C.  Reported, and judged only by F6.

The procedure is fit2's: Gauss-Newton by QR with the whitening at the start, then again with the whitening
frozen at that first solution, errors from the second Jacobian; 60 iterations at most per stage, as kwin_tail.

Known answers:
  KA1  amplitude held at 0: chi2_sol equals kwin_tail_scan.json's baseline (440.2277) to 1e-3;
  KA2  amplitude held at t = 2: chi2_sol equals the scan's t = 2 point (423.678) to 1e-3.

Predictions, written before the run:
  F1  A: t = 1.97 +- 0.10, its error 0.42 to 0.52, chi2_sol 423.5 to 423.8                               (0.8);
  F2  A: the errors grow, from var = var_fixed + (slope * sigma_t)^2 with the scan's slopes: a_g0 by 1.45 to
      1.70, a_g1 by 1.50 to 1.80, kappa_g0 by 1.25 to 1.55, kappa_g1 by 1.10 to 1.35                     (0.6);
  F3  A: the moves, in the adopted errors, are a_g0 -4.9, a_g1 -5.3, kappa_g0 -4.2, kappa_g1 -3.2, each to 0.3,
      and the other eight stay inside 0.2                                                               (0.7);
  F4  B: u between 6 and 10 MeV, chi2_sol within 1.0 of A's                                              (0.6);
  F5  C: |p| below 1 and within 1.5 of its own errors of zero                                            (0.7);
  F6  D: with the 0.5 MeV floor A's t is within 0.47 of A's t at the adopted floor (0.5), and C's p is
      positive, between 0.2 and 1.0, and more than 2 of its errors from zero                             (0.5).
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

FIT = "data_fit_floor_J_jpg2full.json"
ITERS, TOL = 60, 1e-8


def main():
    os.environ["KF_J_MODEL"] = "ktheta_v5_J_jpg2full_full.json"
    import kfit as KF
    recs = KF.layer_arrays()["J"]
    base, der, S = KF.model("J")
    data = KF.data_four("J")
    cells = KF.CELLS["J"]
    for c, r in zip(cells, recs):
        data[c]["dc"] = r["dc"]
    blob = json.load(open(os.path.join(HERE, FIT), encoding="utf-8"))
    par0 = np.array(blob["par"])
    sig0 = np.array(blob["sigma_sol"])[:12]
    theta0 = KF.unpack(par0, "J")[0]
    N_m0 = {c: float(r["fit"]["N_m"]) for c, r in zip(cells, recs)}
    core = json.load(open(os.path.join(HERE, "kcore2.json"), encoding="utf-8"))["cells"]
    delta = np.array([1e3 * ((core[str(c)]["data_core"] - core[str(c)]["data_wide"])
                             - (core[str(c)]["model_core"] - core[str(c)]["model_wide"])) for c in cells])
    TEMPL = {"delta": delta, "flat": np.ones(len(cells)), "pattern": delta - delta.mean()}
    npar = par0.size

    def run(templates, amp_start, free=True):
        T = np.array([TEMPL[t] for t in templates]).reshape(len(templates), len(cells))
        na = len(templates) if free else 0

        def shifted(amp):
            sh = np.asarray(amp, float) @ T if len(templates) else np.zeros(len(cells))
            d = {}
            for i, c in enumerate(cells):
                d[c] = {"n_tot": data[c]["n_tot"], "mom": np.array(data[c]["mom"], dtype=float), "dc": data[c]["dc"]}
                d[c]["mom"][0] += sh[i] * 1e-3
            return d

        def res_jac(par, amp, C4):
            d = shifted(amp)
            r = KF.residuals(par, "J", recs, d, base, der, S, N_m0, C4)
            J = np.zeros((r.size, npar + na))
            J[:, :npar] = KF._jac(par, "J", recs, d, base, der, S, N_m0, C4)
            for j in range(na):
                e = np.zeros(len(templates))
                e[j] = 1e-2
                J[:, npar + j] = (KF.residuals(par, "J", recs, shifted(amp + e), base, der, S, N_m0, C4)
                                  - KF.residuals(par, "J", recs, shifted(amp - e), base, der, S, N_m0, C4)) / 2e-2
            return r, J

        par, amp = par0.copy(), np.array(amp_start, dtype=float)
        last, cov, n_it = np.inf, None, 0
        for stage in (0, 1):
            C4 = KF.whiteners(par, "J", recs, data, base, der, S)
            for it in range(ITERS):
                r, J = res_jac(par, amp, C4)
                d, *_ = np.linalg.lstsq(J, -r, rcond=None)
                cov = KF.scaled_cov(J.T @ J)
                par = par + d[:npar]
                if na:
                    amp = amp + d[npar:]
                n_it += 1
                last = float(np.max(np.abs(d) / np.sqrt(np.maximum(np.diag(cov), 1e-300))))
                if last < TOL:
                    break
        r = KF.residuals(par, "J", recs, shifted(amp), base, der, S, N_m0, C4)
        sg = np.sqrt(np.maximum(np.diag(cov), 0.0))
        # chi2 by block.  Per cell the rows are: the control bins, the four window rows, the tail row.  The four
        # window rows are whitened together by a lower-triangular factor, so they read: the count, the mean given
        # the count, the variance given both, the charge given the three.
        blk = {k: 0.0 for k in ("control", "win_count", "win_mean", "win_var", "win_charge", "tail", "prior", "delta")}
        i = 0
        for rec in recs:
            nb = len(rec["xc"])
            blk["control"] += float(r[i:i + nb] @ r[i:i + nb])
            for j, k in enumerate(("win_count", "win_mean", "win_var", "win_charge", "tail")):
                blk[k] += float(r[i + nb + j] ** 2)
            i += nb + 5
        blk["prior"] = float(r[i:i + 12] @ r[i:i + 12])
        blk["delta"] = float(r[i + 12:] @ r[i + 12:])
        out = {"templates": list(templates), "free": bool(free), "chi2_sol": float(r @ r), "blocks": blk,
               "theta_over_prior": (par[:12] / KF.PRIOR).tolist(),
               "ndf": int(r.size - npar - na), "iters": n_it, "last_step_over_sigma": last,
               "theta": par[:12].tolist(), "sigma": sg[:12].tolist(),
               "move_over_sigma0": ((par[:12] - theta0) / sig0).tolist(), "sigma_ratio": (sg[:12] / sig0).tolist(),
               "sigma_over_prior": (sg[:12] / KF.PRIOR).tolist(), "amp": np.asarray(amp, float).tolist()}
        if na:
            out["amp_sigma"] = sg[npar:].tolist()
            cor = cov / np.outer(np.maximum(sg, 1e-300), np.maximum(sg, 1e-300))
            out["corr_amp_theta"] = cor[npar:, :12].tolist()
            out["corr_amp_amp"] = cor[npar:, npar:].tolist()
        return out

    def show(tag, o):
        m, s = o["move_over_sigma0"], o["sigma_ratio"]
        a = "  ".join("%+.3f +- %.3f" % (x, e) for x, e in zip(o["amp"], o.get("amp_sigma", [0.0] * len(o["amp"]))))
        print("%-12s chi2_sol %.3f / %d  amp %s  last %.1e" % (tag, o["chi2_sol"], o["ndf"], a or "-",
                                                             o["last_step_over_sigma"]), flush=True)
        print("             move  a_g0 %+.2f kappa_g0 %+.2f a_g1 %+.2f kappa_g1 %+.2f   others max %.2f"
              % (m[0], m[1], m[6], m[7], max(abs(m[k]) for k in (2, 3, 4, 5, 8, 9, 10, 11))), flush=True)
        print("             sigma ratio  a_g0 %.2f kappa_g0 %.2f a_g1 %.2f kappa_g1 %.2f   sigma/prior a_g0 %.3f a_g1 %.3f"
              % (s[0], s[1], s[6], s[7], o["sigma_over_prior"][0], o["sigma_over_prior"][6]), flush=True)
        b, tp = o["blocks"], o["theta_over_prior"]
        print("             blocks  control %.2f  count %.2f  mean %.2f  var %.2f  charge %.2f  tail %.2f  prior %.2f  delta %.2f"
              % (b["control"], b["win_count"], b["win_mean"], b["win_var"], b["win_charge"], b["tail"], b["prior"],
                 b["delta"]), flush=True)
        print("             theta/prior  a_g0 %+.2f kappa_g0 %+.3f a_g1 %+.2f kappa_g1 %+.3f  eps_g0 %+.2f eps_g1 %+.2f"
              % (tp[0], tp[1], tp[6], tp[7], tp[5], tp[11]), flush=True)

    out = {"sign": "amplitude > 0: data window mean raised = model window mean lowered = low-mass tail added",
           "delta_MeV": {str(c): float(x) for c, x in zip(cells, delta)}, "names": list(KF.NAMES),
           "sigma0": sig0.tolist(), "theta0": theta0.tolist(), "runs": {}}
    for floor, suffix in ((KF.MEAN_FLOOR_MEASURED["J"], ""), (0.0005, "_floor0p5")):
        KF.MEAN_FLOOR["J"] = floor
        plan = [("base", (), [], False), ("A", ("delta",), [0.0], True)]
        if not suffix:
            plan += [("held_t2", ("delta",), [2.0], False), ("B", ("flat",), [0.0], True)]
        plan += [("C", ("flat", "pattern"), [0.0, 0.0], True)]
        for tag, tm, a0, free in plan:
            o = run(tm, a0, free)
            o["mean_floor_GeV"] = floor
            out["runs"][tag + suffix] = o
            show(tag + suffix, o)
    scan = json.load(open(os.path.join(HERE, "kwin_tail_scan.json"), encoding="utf-8"))
    out["known_answers"] = {"KA1_abs": abs(out["runs"]["base"]["chi2_sol"] - scan["baseline_chi2_sol"]),
                            "KA2_abs": abs(out["runs"]["held_t2"]["chi2_sol"] - scan["scan"]["2"]["chi2_sol"]),
                            "line": 1e-3}
    print(json.dumps(out["known_answers"]), flush=True)
    json.dump(out, open(os.path.join(HERE, "kwin_tail_free.json"), "w", encoding="utf-8"), indent=1)
    print("wrote kwin_tail_free.json", flush=True)


if __name__ == "__main__":
    main()
