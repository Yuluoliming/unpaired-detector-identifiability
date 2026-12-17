# -*- coding: utf-8 -*-
"""The Gauss-Newton loop of the field solve with honest bookkeeping and an end-point check (probe).

Label: probe; my implementation (Fable), no second implementation.  ns_step2.py and vp_worlds.py are not touched: the
functions here replace S2.solve and VW.gn at run time (install / install_gn).

Decision (Ziqing 2026-12-10, item 11 of the candidate text of sections 7 to 9, option (a): "只改记账 + 0.05 安全阀；修掉
1/32 不重算 bug，判停线不动，终点完整一步 > 0.05 sigma_post 拒收").

What S2.solve does (ns_step2.py, the loop of solve; VW.gn is the same loop with a starting point):
    full step dx = H^-1 g; trials lam = 1, 1/2, 1/4, 1/8, 1/16, each evaluated; the first that does not raise the
    objective is taken.  If all five raise it, lam has become 1/32, the point x + dx/32 is taken WITHOUT being
    evaluated, and the objective and the chi2 parts carried into the next iteration (and returned) are those of the
    last trial (lam = 1/16).  Stop: the step actually taken, lam * dx, is below tol of the prior scale; cap on iterations.
What changes here, and nothing else:
    1. five trials failed -> the objective and the chi2 parts are evaluated at the point actually taken (lam = 1/32)
       and these are carried and returned.  The point taken is the same as before.
       effect   the path is the old one as long as that branch is walked only in the last iteration of a solve; when
                it is walked earlier, the next iteration compares its trials with the true objective of its starting
                point and the path may differ.
    2. every iteration is recorded: full step and step taken (in units of the prior scale), lam, whether the objective
       fell ("accepted"), every trial's objective, the objective before and after.
    3. after the loop, one more set of normal equations at the end point gives the full Gauss-Newton step there; it is
       reported in units of the prior scale and in posterior errors of the readings (the installed functionals of
       S2 and the 216 readings of section 8.5).  VALVE = 0.05: above it the solve is flagged "not usable as a reading".
       reason   the stop line bounds the step taken, not the full step: after halvings the full step can be up to 32
                times larger (measured 2026-12-09: both passes of the main configuration stop on a cut step).
       source   0.05 is the line the validation sandbox used for "agrees with the full procedure" (KV2, KV3 of
                vp_worlds.py); Ziqing took it over as the valve on 2026-12-10.
    The stop line, the cap, the order of the arithmetic and the matrix returned (H of the last iteration's starting
    point, as S2.solve returns it) are unchanged.
"""
import numpy as np
import torch

VALVE = 0.05
RECORDS = []                    # one record per call of solve / gn, in call order; the caller pops them
END_CHECK = True                # the extra normal equations at the end point (one Jacobian pass)
S2 = None                       # ns_step2, set by install()


def install(s2):
    """S2.solve becomes solve() of this module.  Returns the original."""
    global S2
    S2 = s2
    old = s2.solve
    s2.solve = solve
    return old


def install_gn(vw):
    """VW.gn becomes gn() of this module (defaults: VW.ITERS and VW.TOL).  Returns the original."""
    global S2
    S2 = vw.S2
    old = vw.gn
    it0, tol0 = vw.ITERS, vw.TOL
    vw.gn = lambda blocks, data, P, x, iters=it0, tol=tol0: gn(blocks, data, P, x, iters, tol)
    return old


def normal(blocks, data, x, P):
    """H = P + J^T W J and g = -P x + J^T W (y - f) at x; the arithmetic of S2.solve, in its order."""
    H = P.clone()
    g = -(P @ x)
    for B, d in zip(blocks, data):
        st, Jr, Jm, Jv = B.stats_and_jac(x)
        Jw, rw = B.white(Jr, d["w_r"]), B.white(d["y_r"] - st["mean"], d["w_r"])
        H += Jw.T @ Jw
        g += Jw.T @ rw
        del Jr, Jw
        for J, y, f, w in ((Jm, d["y_mu"], st["mu"], d["w_mu"]), (Jv, d["y_v"], st["v"], d["w_v"])):
            Js = J * torch.sqrt(w)[:, None]
            H += Js.T @ Js
            g += Js.T @ ((y - f) * torch.sqrt(w))
        del Jm, Jv
    return H, g


def readings216():
    """The 216 readings of section 8.5: scale, K, L per coarse eta bin (3 x 8), the 8 x 12 cell averages of E and of O."""
    NEg, NPg, NG, NU, OFF = S2.NEg, S2.NPg, S2.NG, S2.NU, S2.OFF
    A = np.zeros((216, NU))
    for be in range(8):
        rows = np.arange(be * 6, be * 6 + 6)
        cells = (rows[:, None] * NPg + np.arange(NPg)[None, :]).reshape(-1)
        A[be, cells] = 1.0 / cells.size
        A[8 + be, OFF["K"] + rows] = 1.0 / 6.0
        A[16 + be, OFF["L"] + rows] = 1.0 / 6.0
        for bp in range(12):
            c = (rows[:, None] * NPg + np.arange(bp * 8, bp * 8 + 8)[None, :]).reshape(-1)
            A[24 + be * 12 + bp, c] = 1.0 / c.size
            A[120 + be * 12 + bp, NG + c] = 1.0 / c.size
    return torch.as_tensor(A, dtype=S2.F64, device=S2.DEV)


def end_point(blocks, data, x, P):
    """One more full Gauss-Newton step at x, not taken: its size in the prior scale and in posterior errors."""
    H, g = normal(blocks, data, x, P)
    chol = torch.linalg.cholesky(H)
    del H
    dx = torch.cholesky_solve(g[:, None], chol)[:, 0]
    rel = torch.abs(dx) / S2.SCALE
    NG, NEg = S2.NG, S2.NEg
    out = {"full_step_of_the_prior_scale": float(torch.max(rel)),
           "full_step_of_the_prior_scale_by_field": {"E": float(torch.max(rel[:NG])), "O": float(torch.max(rel[NG:2 * NG])),
                                                     "K": float(torch.max(rel[2 * NG:2 * NG + NEg])), "L": float(torch.max(rel[2 * NG + NEg:]))}}
    worst = 0.0
    for name, A in (("functionals", S2.functionals()), ("readings_216", readings216())):
        X = torch.cholesky_solve(A.T.contiguous(), chol)
        sd = torch.sqrt(torch.diagonal(A @ X))
        v = torch.abs(A @ dx) / sd
        k = int(torch.argmax(v))
        out["full_step_in_posterior_errors_" + name] = {"largest": float(v[k]), "index": k, "readings": int(A.shape[0])}
        worst = max(worst, float(v[k]))
        del X
    out["full_step_in_posterior_errors"] = worst
    out["valve"] = VALVE
    out["usable_as_a_reading"] = bool(worst <= VALVE)
    del chol, dx
    return out


def iterate(blocks, data, P, x, iters, tol, log=None, keep_h=True, end_check=None):
    """The loop.  -> x, chi2 parts at x, H of the last iteration (or None), iterations, last step taken, record."""
    f0, parts = S2.objective(blocks, data, x, P)
    rec = {"objective_at_the_start": f0, "tolerance": tol, "cap": iters, "iterations": []}
    H, it, step = None, -1, float("nan")
    for it in range(iters):
        H, g = normal(blocks, data, x, P)
        dx = torch.linalg.solve(H, g)
        if not keep_h:
            del H
            H = None
        lam, trials, accepted = 1.0, [], False
        for _ in range(5):
            f1, p1 = S2.objective(blocks, data, x + lam * dx, P)
            trials.append([lam, f1])
            if f1 <= f0:
                accepted = True
                break
            lam *= 0.5
        x = x + lam * dx
        if not accepted:                                        # change 1: the point taken (lam = 1/32) is evaluated
            f1, p1 = S2.objective(blocks, data, x, P)
        full = float(torch.max(torch.abs(dx) / S2.SCALE))
        step = lam * full
        rec["iterations"].append({"lam": lam, "accepted": accepted, "all_five_trials_failed": not accepted, "trials": trials,
                                  "objective_before": f0, "objective_after": f1, "objective_rose": bool(f1 > f0),
                                  "full_step_of_the_prior_scale": full, "step_taken_of_the_prior_scale": step})
        if log:
            log("    iteration %d: objective %.4f -> %.4f (step factor %.3g%s, largest move %.3g of the scale)"
                % (it + 1, f0, f1, lam, "" if accepted else ", all five trials failed", step))
        f0, parts = f1, p1
        del dx
        if step < tol:
            break
    its = rec["iterations"]
    rec.update({"iterations_done": it + 1, "stopped_on_the_stop_line": bool(its and its[-1]["step_taken_of_the_prior_scale"] < tol),
                "objective_at_the_end": f0, "iterations_with_a_cut_step": int(sum(i["lam"] < 1.0 for i in its)),
                "iterations_with_all_five_trials_failed": int(sum(i["all_five_trials_failed"] for i in its)),
                "last_iteration": ({"lam": its[-1]["lam"], "accepted": its[-1]["accepted"]} if its else None)})
    if END_CHECK if end_check is None else end_check:
        rec["end_point"] = end_point(blocks, data, x, P)
    return x, parts, H, it + 1, step, rec


def solve(blocks, data, ell, iters=14, tol=1e-3, log=None):
    """Drop-in for S2.solve: -> x, chi2 parts per block, prior term, H, P, iterations.  The record goes to RECORDS."""
    P = S2.prior(ell)
    x = torch.zeros(S2.NU, dtype=S2.F64, device=S2.DEV)
    x, parts, H, n, _, rec = iterate(blocks, data, P, x, iters, tol, log)
    rec["ell"] = float(ell)
    RECORDS.append(rec)
    return x, parts, float(x @ (P @ x)), H, P, n


def gn(blocks, data, P, x, iters, tol):
    """Drop-in for VW.gn: -> x, chi2 parts, prior term, iterations, last step taken.  The record goes to RECORDS."""
    x, parts, _, n, step, rec = iterate(blocks, data, P, x, iters, tol, None, keep_h=False)
    RECORDS.append(rec)
    return x, parts, float(x @ (P @ x)), n, step
