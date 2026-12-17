# -*- coding: utf-8 -*-
"""Why a sparse same-sign template raises the window's background, and how large it is for the template in use
(probe; CPU).

Label: probe; my check (Fable).  Numbers not to be quoted.
tp_template.py, reading 3: thinning the all template with a straight-line ratio raises the fitted B by 4 to 11
percent on average.  Two questions:

  (a) the mechanism.  Candidate: the tail's prior row, (N_c - N_m) / (0.2 N_m).  The data want N_c / N_m = 1.0 to
      1.3; a sparse template lowers the weight of every control bin (their variance is counts + k^2 template) while
      the prior row keeps its weight, so the tail is pulled toward 1 and the background has to rise.  Test: the
      same thinnings with the prior row removed, and with the control bins' variance taken from the template's
      expectation instead of its thinned counts.
  (b) the size for the template in use.  The all template is itself a finite sample.  A ladder of flat thinnings
      (keep a share p of the pairs, p = 0.8, 0.6, 0.4, 0.2) gives B(p); extrapolating in 1/p to 1/p = 0 estimates
      what a noise-free template of the same shape would give (the "simulation-extrapolation" method for a
      regressor measured with error).

Known answer (written before the first run, 2026-12-04):
  KB0  p = 1 gives back B(all) exactly, with and without the prior row, in every cell.
  KB1  the extrapolation recovers a known truth: a synthetic world per cell where the opposite-sign control bins
       and the window total are redrawn from the fit's own model (N_m, N_c, k0, k1 of the stored fit) with a
       template expectation E, the fit sees Poisson(E); the ladder applied to one such realisation, averaged over
       40 worlds, returns B within 2 percent of the truth in the four cells 2, 3, 7, 8 (linear extrapolant).
Predictions (2026-12-04, before the first run; probability):
  PB1 (0.6)  without the prior row the thinnings' mean B is within 2 percent of the dense fit's in cells 2, 3, 7, 8.
  PB2 (0.5)  the ladder's extrapolation to a noise-free template is within 3 percent of B(all) in the four cells of
             the 15-40 GeV class (3, 8, 13, 18), and more than 3 percent below B(all) in at least two of the four
             cells of the 8-15 GeV class (2, 7, 12, 17).
usage: python -B tp_template_bias.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
import tp_template as TT  # noqa: E402

F, B = TT.F, TT.B
CELLS = TT.CELLS
SEED = 20261205
T = 300
LADDER = (0.8, 0.6, 0.4, 0.2)


def fit(rec, prior=True, var_from=None, iters=6):
    """The layer's two fits in its order.  prior=False drops the tail's prior row; var_from = (sc_exp, sw_exp)
    takes the template's variance in the weights from these expectations instead of the counts in rec."""
    xc, dc, fc, sc = rec["xc"], rec["dc"], rec["fc"], rec["sc"]
    xw, dw, fw, sw = rec["xw"], rec["dw"], rec["fw"], rec["sw"]
    vc, vw = (sc, sw) if var_from is None else var_from
    nc = xc.size

    def one(N_m0):
        A = np.zeros((nc + (2 if prior else 1), 4))
        A[:nc, 1], A[:nc, 2], A[:nc, 3] = fc, sc, xc * sc
        A[nc, 0], A[nc, 2], A[nc, 3] = fw.sum(), sw.sum(), (xw * sw).sum()
        y = np.concatenate([dc, [dw.sum()]])
        if prior:
            sig = max(F.TAIL_SIGMA * N_m0, 1.0)
            A[nc + 1, 0], A[nc + 1, 1] = -1.0 / sig, 1.0 / sig
            y = np.concatenate([y, [0.0]])
        u = np.zeros(4)
        u[0], u[2] = N_m0, F.K_TRUE[0]
        for _ in range(iters):
            w = 1.0 / np.clip(y, 1.0, None)
            w[:nc] = 1.0 / np.maximum(np.clip(y[:nc], 1.0, None) + (u[2] + u[3] * xc) ** 2 * vc, 1.0)
            w[nc] = 1.0 / max(y[nc] + float(np.sum((u[2] + u[3] * xw) ** 2 * vw)), 1.0)
            M = (A * w[:, None]).T @ A
            u = np.linalg.solve(M, (A * w[:, None]).T @ y)
        return u

    u = one(float(one(float(dw.sum()) * 0.9)[0]))
    return {"u": u, "B": float(u[2] * sw.sum() + u[3] * (xw * sw).sum()), "t": float(u[1] / u[0])}


def thin(rec, rng, p):
    r2 = dict(rec)
    r2["sc"] = rng.binomial(rec["sc"].astype(np.int64), p).astype(float)
    r2["sw"] = rng.binomial(rec["sw"].astype(np.int64), p).astype(float)
    return r2


def ladder(rec, rng, n, prior=True):
    """Mean B at each rung, then the straight-line and the parabola extrapolation in 1/p to 1/p = 0."""
    xs, ys = [1.0], [fit(rec, prior)["B"]]
    for p in LADDER:
        ys.append(float(np.mean([fit(thin(rec, rng, p), prior)["B"] for _ in range(n)])))
        xs.append(1.0 / p)
    xs, ys = np.array(xs), np.array(ys)
    lin = np.polyfit(xs, ys, 1)
    par = np.polyfit(xs, ys, 2)
    return {"inv_p": xs.tolist(), "B": ys.tolist(), "linear_at_zero": float(lin[1]), "parabola_at_zero": float(par[2])}


def main():
    rng = np.random.default_rng(SEED)
    z = np.load(os.path.join(HERE, "tp_data.npz"))
    st = TT.stored("all")
    c_, win, lo, hi, x = B.masks("J")
    use = lo | hi | win
    rep = {"label": "probe; the bias of the layer's fit with a sparse template", "cells": list(CELLS), "T": T, "ladder": list(LADDER)}
    kb0, A_, L_ = 0.0, {}, {}
    for i, cell in enumerate(CELLS):
        rec = TT.rec_of("all", cell)
        n, k = z["ss_all"][i, 0].astype(float), z["ss_kept"][i, 0].astype(float)
        beta, _, _, _ = TT.binom_fit(x[use], n[use], k[use], 1)
        pc, pw = np.clip(beta[0] + beta[1] * rec["xc"], 0, 1), np.clip(beta[0] + beta[1] * rec["xw"], 0, 1)
        dense = {pr: fit(rec, pr) for pr in (True, False)}
        kb0 = max(kb0, abs(dense[True]["B"] / st[cell]["B"] - 1.0), abs(fit(thin(rec, rng, 1.0), False)["B"] / dense[False]["B"] - 1.0))
        res = {"with_prior": [], "no_prior": [], "expected_variance": []}
        tt = {"with_prior": [], "no_prior": []}
        for _ in range(T):
            r2 = dict(rec)
            r2["sc"] = rng.binomial(rec["sc"].astype(np.int64), pc).astype(float)
            r2["sw"] = rng.binomial(rec["sw"].astype(np.int64), pw).astype(float)
            a, b = fit(r2, True), fit(r2, False)
            res["with_prior"].append(a["B"]); res["no_prior"].append(b["B"])
            tt["with_prior"].append(a["t"]); tt["no_prior"].append(b["t"])
            res["expected_variance"].append(fit(r2, True, var_from=(rec["sc"] * pc, rec["sw"] * pw))["B"])
        A_[cell] = {"dense_B": dense[True]["B"], "dense_B_no_prior": dense[False]["B"], "dense_t": dense[True]["t"], "dense_t_no_prior": dense[False]["t"],
                    "mean_ratio_with_prior": float(np.mean(res["with_prior"]) / dense[True]["B"]),
                    "mean_ratio_no_prior": float(np.mean(res["no_prior"]) / dense[False]["B"]),
                    "mean_ratio_expected_variance": float(np.mean(res["expected_variance"]) / dense[True]["B"]),
                    "error_of_mean_ratio": float(np.std(res["with_prior"]) / dense[True]["B"] / np.sqrt(T)),
                    "error_of_mean_ratio_no_prior": float(np.std(res["no_prior"]) / dense[False]["B"] / np.sqrt(T)),
                    "mean_t_with_prior": float(np.mean(tt["with_prior"])), "mean_t_no_prior": float(np.mean(tt["no_prior"]))}
        L_[cell] = {"with_prior": ladder(rec, rng, 120, True), "no_prior": ladder(rec, rng, 120, False)}
        print("cell %2d done" % cell, flush=True)
    rep["KB0"] = {"largest_relative_difference": kb0, "pass": bool(kb0 < 1e-12)}
    # KB1: the ladder on synthetic worlds with a known B
    kb1 = {}
    for cell in (2, 3, 7, 8):
        rec = TT.rec_of("all", cell)
        u = np.array([st[cell]["N_m"], st[cell]["N_c"], st[cell]["k0"], st[cell]["k1"]])
        Ec, Ew = rec["sc"].astype(float), rec["sw"].astype(float)            # the template's expectation in this world
        Btrue = float(np.sum((u[2] + u[3] * rec["xw"]) * Ew))
        got_lin, got_par, got_raw = [], [], []
        for _ in range(40):
            r2 = dict(rec)
            r2["dc"] = rng.poisson(np.clip(rec["fc"] * u[1] + (u[2] + u[3] * rec["xc"]) * Ec, 0, None)).astype(float)
            tot = rng.poisson(rec["fw"].sum() * u[0] + Btrue)
            r2["dw"] = rec["dw"] * (tot / rec["dw"].sum())                    # only the window's total enters the fit
            r2["sc"], r2["sw"] = rng.poisson(Ec).astype(float), rng.poisson(Ew).astype(float)
            lad = ladder(r2, rng, 20, True)
            got_lin.append(lad["linear_at_zero"]); got_par.append(lad["parabola_at_zero"]); got_raw.append(lad["B"][0])
        kb1[cell] = {"B_true": Btrue, "raw_over_true": float(np.mean(got_raw) / Btrue), "linear_over_true": float(np.mean(got_lin) / Btrue),
                     "parabola_over_true": float(np.mean(got_par) / Btrue), "error": float(np.std(got_lin) / Btrue / np.sqrt(40))}
    rep["KB1"] = {"cells": {str(c): kb1[c] for c in kb1}, "pass": bool(all(abs(kb1[c]["linear_over_true"] - 1.0) < 0.02 for c in kb1))}
    rep["mechanism"] = {str(c): A_[c] for c in CELLS}
    rep["ladder"] = {str(c): L_[c] for c in CELLS}
    ext = {c: L_[c]["with_prior"]["linear_at_zero"] / A_[c]["dense_B"] for c in CELLS}
    P = {"PB1": bool(all(abs(A_[c]["mean_ratio_no_prior"] - 1.0) < 0.02 for c in (2, 3, 7, 8))),
         "PB2": bool(all(abs(ext[c] - 1.0) < 0.03 for c in (3, 8, 13, 18)) and sum(ext[c] < 0.97 for c in (2, 7, 12, 17)) >= 2)}
    rep["predictions"] = P
    hdr = "%-34s" + " %8s" * 8
    row = lambda name, f: print(hdr % ((name,) + tuple(f(c) for c in CELLS)))
    print(hdr % (("cell",) + CELLS))
    print("--- (a) thinnings with the kept / all line: mean B over the dense fit's B")
    row("with the prior row", lambda c: "%.3f" % A_[c]["mean_ratio_with_prior"])
    row("  error of the mean", lambda c: "%.3f" % A_[c]["error_of_mean_ratio"])
    row("without the prior row", lambda c: "%.3f" % A_[c]["mean_ratio_no_prior"])
    row("  error of the mean", lambda c: "%.3f" % A_[c]["error_of_mean_ratio_no_prior"])
    row("prior row, expected variance", lambda c: "%.3f" % A_[c]["mean_ratio_expected_variance"])
    row("t dense, with prior", lambda c: "%.3f" % A_[c]["dense_t"])
    row("t thinned, with prior", lambda c: "%.3f" % A_[c]["mean_t_with_prior"])
    row("t dense, no prior", lambda c: "%.3f" % A_[c]["dense_t_no_prior"])
    row("t thinned, no prior", lambda c: "%.3f" % A_[c]["mean_t_no_prior"])
    row("B dense no prior / with prior", lambda c: "%.3f" % (A_[c]["dense_B_no_prior"] / A_[c]["dense_B"]))
    print("--- (b) the ladder of flat thinnings: B(p) / B(all), then the extrapolation to a noise-free template")
    for j, p in enumerate((1.0,) + LADDER):
        row("p = %.1f" % p, lambda c: "%.3f" % (L_[c]["with_prior"]["B"][j] / A_[c]["dense_B"]))
    row("linear, at 1/p = 0", lambda c: "%.3f" % ext[c])
    row("parabola, at 1/p = 0", lambda c: "%.3f" % (L_[c]["with_prior"]["parabola_at_zero"] / A_[c]["dense_B"]))
    row("no prior: linear, at 1/p = 0", lambda c: "%.3f" % (L_[c]["no_prior"]["linear_at_zero"] / A_[c]["dense_B_no_prior"]))
    print("KB0 " + json.dumps(rep["KB0"]))
    print("KB1 " + json.dumps(rep["KB1"]))
    print("predictions " + json.dumps(P))
    json.dump(rep, open(os.path.join(HERE, "tp_template_bias.json"), "w", encoding="utf-8"), indent=1, default=float)


if __name__ == "__main__":
    main()
