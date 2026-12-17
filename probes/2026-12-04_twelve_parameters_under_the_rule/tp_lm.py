# -*- coding: utf-8 -*-
"""A damped solver for the fit, and the quadratic-form model fitted with it from several starts (probe; CPU).

Label: probe; my implementation (Fable), no second implementation.  Sandbox numbers, not results.
Why: the stored fit Vq (kbase4.json, adopted 2026-12-04 by a rule I wrote) has "iters": [40, 40]: both passes of the
plain Gauss-Newton of kbase.gn stopped at its cap of 40 iterations.  The point is not a minimum (tp_hold_grad.py:
one more least-squares step moves c_g1 by 0.92 of its error).  All the linear-table fits converge in 6 to 8 and 3
to 4 iterations.  With the quadratic form the model is of second order in c, s; Gauss-Newton drops the term
"residual times second derivative", and where the first derivative is near zero its iteration need not contract.

The solver here: Levenberg-Marquardt on the same residuals and the same numerical Jacobian, columns scaled to unit
norm, a step accepted only if chi2 goes down.  Convergence is judged on the UNDAMPED least-squares step (zero at a
stationary point): largest |step| / error below the same tolerance as kbase.gn.  install() replaces kbase.gn, so
kbase1.two_pass and the freeze cycle of fitv2.fit are unchanged.

Known answer and predictions, written before the first run (2026-12-04):
  KL0  on a linear configuration (TP_BASE=kbase4_Vzh.json, start = its own parameters and start = Vf's): the same
       fit as stored, chi2 within 1e-3 and the twelve within 1e-3 of an error; iterations not at the cap.
  PL1 (0.7)  on the quadratic model (TP_BASE=kbase4.json) every start converges in both passes (undamped step below
             the tolerance before 300 iterations) and the freeze cycle reaches its fixed point within 12 cycles.
  PL2 (0.5)  from the stored Vq: chi2 ends between 0.1 and 5 below the stored 515.99, and each of the eight
             (a, kappa, d, eps) within 0.6 of an error of the stored value.
  PL3 (0.5)  the starts do not all end at one point: at least two minima whose c_g0 differ by more than 2e-3.
  PL4 (0.6)  in every minimum found |c_g0| is between 3e-3 and 7e-3.
usage: TP_BASE=<kbase4 file> [TP_TAG=<tag>] python -B tp_lm.py -> tp_lm_<tag>.json
"""
import json
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fitv4 as F  # noqa: E402

KB, KF = F.KB, F.KF
MAX_IT = 300
LOG = []


def gn_lm(x0, ctx, iters=MAX_IT, tol=1e-2):
    """Same signature and return as kbase.gn: (x, chi2 history, iterations, last undamped move, chi2)."""
    x = np.array(x0, float)
    r = KB.r_of(x, ctx)
    f = float(r @ r)
    n = x.size
    lam, hist, mv0, it, why = 0.0, [], None, 0, "cap"
    for it in range(MAX_IT):
        J = KB.jac_of(x, ctx)
        sig = np.sqrt(np.maximum(np.diag(KF.scaled_cov(J.T @ J)), 1e-300))
        sc = np.linalg.norm(J, axis=0)
        sc[sc == 0] = 1.0
        Js = J / sc
        d0 = np.linalg.lstsq(Js, -r, rcond=None)[0] / sc
        mv0 = float(np.max(np.abs(d0) / sig))
        hist.append(f)
        if mv0 < tol:
            why = "converged"
            break
        ok = False
        for _ in range(40):
            if lam == 0.0:
                d = d0
            else:
                A = np.vstack([Js, np.sqrt(lam) * np.eye(n)])
                d = np.linalg.lstsq(A, np.concatenate([-r, np.zeros(n)]), rcond=None)[0] / sc
            rn = KB.r_of(x + d, ctx)
            fn = float(rn @ rn)
            if fn < f:
                ok = True
                break
            lam = 1e-6 if lam == 0.0 else lam * 4.0
        if not ok:
            why = "no descent"
            break
        x, r, f = x + d, rn, fn
        lam = lam / 4.0 if lam > 1e-9 else 0.0
    LOG.append({"iterations": it + 1, "why": why, "last_undamped_move": mv0, "lambda": lam, "chi2": f})
    return x, hist, it + 1, mv0, f


def install():
    KB.gn = gn_lm


def main():
    t0 = time.time()
    base = os.environ.get("TP_BASE", "kbase4.json")
    tag = os.environ.get("TP_TAG", os.path.splitext(base)[0].replace("kbase4_", "").replace("kbase4", "Vq"))
    kb = F.configure_from(os.path.join(HERE, base))
    install()
    th0, sg0 = np.array(kb["theta"], float), np.array(kb["sigma"][:12], float)
    load = lambda n: json.load(open(os.path.join(HERE, n), encoding="utf-8"))
    four = [2, 3, 8, 9]
    starts = {"stored": np.array(kb["par"], float)}
    if F.CFG.get("quadratic"):
        kz = load("kbase4_Vzh.json")
        ph = json.load(open(os.path.join(F.PROBES, "2026-12-03_phi_binning", "phi_analysis.json"), encoding="utf-8"))["fits"]["all mean+charge"]["theta"]
        m = np.array(kb["par"], float)
        m[four] = -m[four]
        z = np.array(kz["par"], float)
        p = z.copy()
        p[four] = ph
        c = z.copy()
        c[four] = [5e-3, 0.0, 0.0, 0.0]
        starts.update({"mirrored": m, "zero": z, "phi_rows": p, "c_g0_plus": c})
    else:
        starts["from_Vf"] = np.array(load("kbase4_Vf.json")["par"], float)
    out = {"label": "probe; the fit with a damped solver", "baseline": base, "stored_iters": kb.get("iters"), "stored_chi2": kb["chi2"], "names": list(F.NAMES),
           "stored_theta": th0.tolist(), "stored_sigma": sg0.tolist(), "runs": {}}
    for name, x0 in starts.items():
        LOG.clear()
        t1 = time.time()
        o, _ = F.fit(x0, ctx=F.new_context())
        th, sg = np.array(o["theta"], float), np.array(o["sigma"][:12], float)
        rows = {k: [float(o["blocks"][k][0]), int(o["blocks"][k][1])] for k in o["blocks"]}
        last = LOG[-2:]
        out["runs"][name] = {"chi2": float(o["chi2"]), "theta": th.tolist(), "sigma": sg.tolist(), "par": np.array(o["par"], float).tolist(),
                             "move_vs_stored": ((th - th0) / sg0).tolist(), "freeze_cycles": o["freeze_cycles"], "freeze_moves": o["freeze_moves"],
                             "iters": o["iters"], "last_two_passes": last, "all_passes": [[e["iterations"], e["why"]] for e in LOG], "blocks": rows,
                             "seconds": time.time() - t1}
        print("%-10s chi2 %9.4f (%+8.4f)  cycles %d  last passes %s  %.0f s" % (name, o["chi2"], o["chi2"] - kb["chi2"], o["freeze_cycles"],
              [(e["iterations"], e["why"], "%.1e" % e["last_undamped_move"]) for e in last], time.time() - t1), flush=True)
        print("    theta: " + " ".join("%s %+.4e" % (F.NAMES[i], th[i]) for i in range(12)), flush=True)
        print("    vs stored (stored errors): " + " ".join("%+.2f" % v for v in (th - th0) / sg0), flush=True)
        print("    blocks: " + "  ".join("%s %.1f/%d" % (k, v[0], v[1]) for k, v in rows.items() if k.split()[-1] in ("mean", "variance", "charge")), flush=True)
    out["seconds"] = time.time() - t0
    json.dump(out, open(os.path.join(HERE, "tp_lm_%s.json" % tag), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
