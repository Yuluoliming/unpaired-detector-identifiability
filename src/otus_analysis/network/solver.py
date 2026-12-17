# -*- coding: utf-8 -*-
"""otus_analysis.network.solver -- the fine-grid Gauss-Newton of step two and the closed form of the linear case.

gauss_newton is ns_step2.solve with the prior, the scale of the stop line and the strength given as arguments; the
blocks are duck-typed as in ns_step2 / nd_step2:
    B.stats(x)            -> {"mean": phi-row means, "mu": group window means, "v": group window variances}
    B.stats_and_jac(x)    -> (stats, J of the row means, J of mu, J of v), J over the unknowns
    B.white(V, w)         -> sqrt(w) x (V with each offset group's weighted mean removed)
    B.chi2(stats, d)      -> [phi rows, group means, group variances]
    d (per block)         {"y_r", "w_r", "y_mu", "w_mu", "y_v", "w_v"}
One iteration: H = P + sum Jw^T Jw (+ the group rows), g = -P x + sum Jw^T rw, dx = H^-1 g; the step is halved
up to `halvings` times until the objective (chi2 + x^T P x) does not rise; stop when the largest |step| / scale is
below tol.  As in ns_step2, if no trial is accepted the step taken is the last factor halved once more while the
objective kept is that of the last trial (a quirk kept so that the old runs are reproduced).
The device is the prior's; nothing here calls cuda.

closed_form is the solve of nw_closed_form.main for linear rows: x = (Aw^T Aw + P)^-1 Aw^T yw.
"""
import numpy as np
import torch

from .grid import scale_vector
from .helpers import DEVICE, F64
from .prior import ELL, SIGMA_SCALE, prior_matrix


def objective(blocks, data, x, P):
    """sum of the blocks' chi2 parts plus x^T P x, and the parts (ns_step2.objective)."""
    parts = [B.chi2(B.stats(x), d) for B, d in zip(blocks, data)]
    return float(sum(sum(p) for p in parts) + x @ (P @ x)), parts


def _normal_equations(blocks, data, x, P):
    """H and g of one Gauss-Newton iteration."""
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
    return H, g


def gauss_newton(blocks, data, P, scale, iters=14, tol=1e-3, halvings=5, log=None):
    """Gauss-Newton with step halving from zero fields (ns_step2.solve).  P: the prior as a float64 tensor (its device
    is used); scale: the stop line's scale per unknown.  -> {"x", "parts", "prior_term", "H", "iterations",
    "last_step", "stopped_before_the_cap"} (the last is nd_step2's "reached_the_stop_line", iterations < iters);
    log(text) is called once per iteration if given."""
    if halvings < 1:
        raise ValueError("halvings is at least 1 (the step is accepted after evaluating the objective)")
    scale = torch.as_tensor(np.asarray(scale, dtype=np.float64), dtype=F64, device=P.device)
    x = torch.zeros(P.shape[0], dtype=F64, device=P.device)
    f0, parts = objective(blocks, data, x, P)
    H, step, it = None, float("inf"), -1
    for it in range(iters):
        H, g = _normal_equations(blocks, data, x, P)
        dx = torch.linalg.solve(H, g)
        lam = 1.0
        for _ in range(halvings):
            f1, p1 = objective(blocks, data, x + lam * dx, P)
            if f1 <= f0:
                break
            lam *= 0.5
        x, step = x + lam * dx, float(torch.max(torch.abs(lam * dx) / scale))
        if log:
            log("iteration {}: objective {:.1f} -> {:.1f} (step factor {:.3g}, largest move {:.3g} of the scale)".format(it + 1, f0, f1, lam, step))
        f0, parts = f1, p1
        if step < tol:
            break
    return {"x": x, "parts": parts, "prior_term": float(x @ (P @ x)), "H": H, "iterations": it + 1,
            "last_step": step, "stopped_before_the_cap": bool(it + 1 < iters)}


def solve_step2(blocks, data, ell=ELL, scale="wide", sigma=SIGMA_SCALE, iters=14, tol=1e-3, device=DEVICE, log=None):
    """gauss_newton with the prior of step two at strength ell (old default 0.25) and scale kind (old default after
    2026-12-04: "wide"), on a device (the probes': cuda).  Returns gauss_newton's dict plus "P"."""
    P = torch.as_tensor(prior_matrix(ell, scale, sigma), dtype=F64, device=device)
    out = gauss_newton(blocks, data, P, scale_vector(2), iters=iters, tol=tol, log=log)
    out["P"] = P
    return out


def closed_form(Aw, yw, P):
    """x = (Aw^T Aw + P)^-1 Aw^T yw for whitened linear rows (numpy; nw_closed_form.main)."""
    return np.linalg.solve(Aw.T @ Aw + P, Aw.T @ yw)
