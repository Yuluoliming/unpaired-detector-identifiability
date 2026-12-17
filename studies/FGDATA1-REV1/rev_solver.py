# -*- coding: utf-8 -*-
"""FGDATA1-REV1: the Gauss-Newton loop of 8.5 (written from the frozen text), with the bookkeeping and the safety valve.

8.5 -> code:
  * Gauss-Newton on the fine grid; each step tries the full step first and halves it while the objective does not go
    down, at most to 1/32 (five trials: 1, 1/2, 1/4, 1/8, 1/16; if all five fail the step 1/32 is taken);
  * bookkeeping (decided 2026-12-10): when all five trials fail, the objective is re-evaluated at the point actually
    taken (1/32), and that value is carried on and returned;
  * stop: the step actually taken (factor x full step), largest over the unknowns in units of the prior scale
    (S2.SCALE), below 1e-3; cap 60 iterations; the solution is the end point of this iteration;
  * safety valve: at the end point one more full Gauss-Newton step is computed and not taken; its size in posterior
    errors, largest over the 48 functionals and the 216 readings, must be <= 0.05 for the solve to be used as a reading.
Objective = sum of the blocks' chi2 (phi rows whitened with one free offset per group; group means; group variances;
charge rows) + x^T P x.  Normal equations H = P + sum J_w^T J_w, g = -P x + sum J_w^T r_w.
The linear algebra (P, H, solves, Cholesky) runs on the CPU in float64 (the GPU is shared; only the chains and the
Jacobians are on the GPU); the products J^T J are formed on the GPU and moved.
"""
import time

import numpy as np
import torch

import rev_env as E

S2, DEV, F64, NU, NG, NEg = E.S2, E.DEV, E.F64, E.NU, E.NG, E.NEg
CPU = torch.device("cpu")
SCALE = S2.SCALE.to(CPU)


def cpu(t):
    return t.to(CPU) if t.device != CPU else t


def objective(blocks, data, x, P):
    parts = [B.chi2(B.stats(x), d) for B, d in zip(blocks, data)]
    xc = cpu(x)
    return float(sum(sum(p) for p in parts) + xc @ (P @ xc)), parts


def normal(blocks, data, x, P):
    """H (CPU) = P + sum J_w^T J_w ; g (CPU) = -P x + sum J_w^T r_w."""
    xc = cpu(x)
    H = P.clone()
    g = -(P @ xc)
    for B, d in zip(blocks, data):
        st, Jr, Jm, Jv = B.stats_and_jac(x)
        Jw, rw = B.white(Jr, d["w_r"]), B.white(d["y_r"] - st["mean"], d["w_r"])
        H += cpu(Jw.T @ Jw)
        g += cpu(Jw.T @ rw)
        del Jr, Jw, rw
        for J, y, f, w in ((Jm, d["y_mu"], st["mu"], d["w_mu"]), (Jv, d["y_v"], st["v"], d["w_v"])):
            if J.shape[0] == 0:
                continue
            sw = torch.sqrt(w)
            Js = J * sw[:, None]
            H += cpu(Js.T @ Js)
            g += cpu(Js.T @ ((y - f) * sw))
            del Js
        del Jm, Jv, st
        if DEV.type == "cuda":
            torch.cuda.empty_cache()
    return H, g


def functionals():
    return cpu(S2.functionals())


def end_point(blocks, data, x, P, A216):
    """One more full step at x, not taken: size in the prior scale (by field) and in posterior errors (48 functionals,
    216 readings).  Also returns H and its Cholesky factor at x (the posterior of 8.5 is H^-1 there)."""
    H, g = normal(blocks, data, x, P)
    L = torch.linalg.cholesky(H)
    dx = torch.cholesky_solve(g[:, None], L)[:, 0]
    rel = torch.abs(dx) / SCALE
    out = {"full_step_of_the_prior_scale": float(rel.max()),
           "by_field": {"E": float(rel[:NG].max()), "O": float(rel[NG:2 * NG].max()), "K": float(rel[2 * NG:2 * NG + NEg].max()), "L": float(rel[2 * NG + NEg:].max())}}
    worst = 0.0
    for name, A in (("functionals_48", functionals()), ("readings_216", A216)):
        X = torch.cholesky_solve(A.T.contiguous(), L)
        sd = torch.sqrt(torch.diagonal(A @ X))
        v = torch.abs(A @ dx) / sd
        k = int(torch.argmax(v))
        out["full_step_in_posterior_errors_" + name] = {"largest": float(v[k]), "index": k}
        worst = max(worst, float(v[k]))
    out["full_step_in_posterior_errors"] = worst
    out["valve"] = E.VALVE
    out["usable_as_a_reading"] = bool(worst <= E.VALVE)
    return out, H, L


def solve(blocks, data, P, x0=None, cap=E.CAP, tol=E.TOL, log=print):
    """-> x (on DEV), chi2 parts at x, record of the iterations."""
    x = torch.zeros(NU, dtype=F64, device=DEV) if x0 is None else x0.clone().to(DEV)
    t0 = time.time()
    f0, parts = objective(blocks, data, x, P)
    rec = {"objective_at_the_start": f0, "tolerance": tol, "cap": cap, "iterations": []}
    it = -1
    for it in range(cap):
        H, g = normal(blocks, data, x, P)
        dx = torch.linalg.solve(H, g)
        del H, g
        dxd = dx.to(DEV)
        lam, trials, accepted, f1, p1 = 1.0, [], False, None, None
        for _ in range(5):
            f1, p1 = objective(blocks, data, x + lam * dxd, P)
            trials.append([lam, f1])
            if f1 <= f0:
                accepted = True
                break
            lam *= 0.5
        x = x + lam * dxd
        if not accepted:                                        # bookkeeping: the point taken (1/32) is evaluated
            f1, p1 = objective(blocks, data, x, P)
        full = float(torch.max(torch.abs(dx) / SCALE))
        step = lam * full
        rec["iterations"].append({"lam": lam, "accepted": accepted, "all_five_trials_failed": not accepted, "trials": trials,
                                  "objective_before": f0, "objective_after": f1, "full_step_of_the_prior_scale": full, "step_taken_of_the_prior_scale": step})
        log("    iteration %d: objective %.4f -> %.4f (factor %.4g%s; step taken %.3g of the prior scale; %.0f s)"
            % (it + 1, f0, f1, lam, "" if accepted else ", all five failed", step, time.time() - t0))
        f0, parts = f1, p1
        del dx, dxd
        if step < tol:
            break
    its = rec["iterations"]
    rec.update({"iterations_done": it + 1, "stopped_on_the_stop_line": bool(its and its[-1]["step_taken_of_the_prior_scale"] < tol),
                "hit_the_cap": bool(not (its and its[-1]["step_taken_of_the_prior_scale"] < tol)), "objective_at_the_end": f0,
                "iterations_with_a_cut_step": int(sum(i["lam"] < 1.0 for i in its)),
                "iterations_with_all_five_trials_failed": int(sum(i["all_five_trials_failed"] for i in its)), "seconds": time.time() - t0})
    return x, parts, rec
