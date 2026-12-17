# -*- coding: utf-8 -*-
"""Which same-sign template under the rule: every same-sign pair, or the ones that pass the rule (probe; CPU).

Label: probe; my check (Fable).  Numbers not to be quoted.
tp_layer.py found that the window's background B differs between the two templates by 8 to 17 percent in six of
the eight cells.  Both fits use the same opposite-sign control bins; with a free straight line k(x) = k0 + k1 x
multiplying the template they can differ only if kept / all is not a straight line in mass.  Two readings:

  (1) from the same-sign pairs alone: kept_i ~ Binomial(all_i, p(x_i)), p a straight line against a parabola, on
      the bins the layer uses (2.70 to 3.50); and the factor by which a line fitted on the control bands alone
      mispredicts the kept pairs inside the window (this is what the two layers' B should differ by);
  (2) from the opposite-sign control bins: the layer's own fit with one more column, k(x) = k0 + k1 x + k2 x^2,
      for both templates.  The template whose straight line is adequate needs no k2 and keeps its B.

Known answers (written before the first run, 2026-12-04):
  KQ0  with the k2 column removed, the fit of this script gives back the stored layer's (N_m, N_c, k0, k1) to
       1e-9 relative, both templates, eight cells.
  KQ1  a synthetic check of reading (1): kept drawn as Binomial(all, p) with p a known parabola (curvature
       -1.0 per GeV^2 relative) in the eight cells' own all-counts; the fitted relative curvature has pull width
       0.8 to 1.2 and |mean pull| < 0.3 over 400 draws (seed 20261204).
Predictions (2026-12-04, before the first run; probability):
  PQ1 (0.7)  reading (1): the relative curvature of kept / all is negative in all four cells of the 8-15 GeV
             class (2, 7, 12, 17) and beyond 2 errors in at least two of them.
  PQ2 (0.7)  the misprediction factor of reading (1) agrees with the observed B(kept) / B(all) within 3 percent
             in cells 2, 3, 7, 8 (the opposite-sign data cancel in the comparison).
  PQ3 (0.5)  reading (2), template "all": with k2 free, B moves toward the "kept" value (by more than a third of
             the gap) in at least three of the four cells 2, 7, 12, 17.
  PQ4 (0.5)  reading (2): |k2| / error is below 2 in at least six cells for the template "kept".

First run (kept as log_template_first_run.txt, tp_template_first_run.json): KQ0 failed at 7.7e-5.  The cause was
this script, not the layer: the layer fits twice and the tail prior's width in the second fit is 20 percent of the
FIRST fit's N_m; the script passed the second fit's N_m.  Now the two fits are done in the same order.  KQ1 passed;
PQ1, PQ2, PQ3 missed, PQ4 hit.  What the misses say: kept / all IS a straight line in mass in seven cells (only
cell 13 has curvature, +3.8 errors), yet the two layers' B differ by 8 to 10 percent in cells 2 and 7.

Reading (3), added after that first run and written before its own first run:
  the kept template is replaced by a random thinning of the all template with the fitted straight line p(x)
  (so its ratio to "all" is a straight line by construction), 400 times per cell, and the layer's fit is redone
  on the same opposite-sign bins.  The spread of B over the thinnings is the part of B's error that comes from
  the kept template being one sparse realisation; the layer's own sB is compared with it.
  KQ2  thinning with p = 1 gives back B(all) exactly (the same arrays go in).
  PQ5 (0.6)  the observed B(kept) / B(all) lies within 2 spreads of the thinnings' mean in at least seven cells.
  PQ6 (0.5)  the thinnings' spread alone is more than 0.8 of the layer's sB(kept) in cells 2 and 7 (the layer's
             error would then leave almost nothing for the opposite-sign counts, i.e. it is too small).
  PQ7 (0.6)  the thinnings' mean B is within 2 percent of B(all) in the four cells with more than 2,500 kept
             pairs (2, 3, 7, 8): the fit with a sparse template is not biased, only noisy.

Second run (kept as log_template_second_run.txt, tp_template_second_run.json): KQ0, KQ1, KQ2 passed; PQ5, PQ6 hit,
PQ7 missed: the thinnings' mean B is 4 to 11 percent above B(all).  tp_template_bias.py and tp_template_tilt.json
then showed that this is not noise and not the tail's prior: a template multiplied by a noise-free straight line
gives the same rise.  It is geometry.  If background / all is a straight line k(x), then background / kept is
k(x) / p(x), a line divided by a line, which is curved; a straight line forced through the control bands then
overshoots inside the window.  A unit correction as well: x is (m - 3.0969 GeV) / 0.475 GeV (bg_layer.masks), not
GeV; the slopes and curvatures of the first two runs were per unit of x, and are now labelled so.

Reading (2b), coded after the second run (no prediction: the numbers were worked out by hand from readings 1 and 2
before it was coded).  At most one of the two templates can have a straight-line k.  The fit with k2 on the all
template says which:
  H_all   k is a straight line on the all template           ->  k2(all) = 0
  H_kept  k is a straight line on the kept template          ->  k2(all) = k1(kept) * p1,  p(x) = p0 + p1 x
The fitted k2(all) and its error against the two expectations, per cell and summed (chi2 over eight cells).
usage: python -B tp_template.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
LAYER = os.path.join(PROBES, "2026-11-29_background_layer")
sys.path.insert(0, LAYER)
sys.stdout.reconfigure(encoding="utf-8")
import bg_fitlayer as F  # noqa: E402

B = F.B
CELLS = (2, 3, 7, 8, 12, 13, 17, 18)
KEYS = ("xc", "dc", "fc", "sc", "xw", "dw", "fw", "sw")
SEED = 20261204
XUNIT = 0.475                     # GeV per unit of x: x = (m - 3.0969) / (half of the 2.60 to 3.55 range), bg_layer.masks


def rec_of(variant, cell):
    a = np.load(os.path.join(HERE, "layer_" + variant, "bg_fitlayer_arrays.npz"))
    return {k: a["J_%d_%s" % (cell, k)] for k in KEYS}


def stored(variant):
    d = json.load(open(os.path.join(HERE, "layer_" + variant, "bg_fitlayer.json"), encoding="utf-8"))["J"]
    return {c: d[str(c)]["fit"] for c in CELLS}


def fit_k(rec, N_m0, quad, iters=60):
    """The layer's fit (bg_fitlayer.fit) with an optional k2 column.  Returns u, Cov, B, sB, chi2, ndf, last step."""
    xc, dc, fc, sc = rec["xc"], rec["dc"], rec["fc"], rec["sc"]
    xw, dw, fw, sw = rec["xw"], rec["dw"], rec["fw"], rec["sw"]
    nc, npar = xc.size, 5 if quad else 4
    A = np.zeros((nc + 2, npar))
    A[:nc, 1], A[:nc, 2], A[:nc, 3] = fc, sc, xc * sc
    A[nc, 0], A[nc, 2], A[nc, 3] = fw.sum(), sw.sum(), (xw * sw).sum()
    if quad:
        A[:nc, 4], A[nc, 4] = xc ** 2 * sc, (xw ** 2 * sw).sum()
    sig = max(F.TAIL_SIGMA * N_m0, 1.0)
    A[nc + 1, 0], A[nc + 1, 1] = -1.0 / sig, 1.0 / sig
    y = np.concatenate([dc, [dw.sum()], [0.0]])
    u = np.zeros(npar)
    u[0], u[2] = N_m0, F.K_TRUE[0]
    step = np.inf
    for it in range(iters):
        k2 = u[4] if quad else 0.0
        w = 1.0 / np.clip(y, 1.0, None)
        w[:nc] = 1.0 / np.maximum(np.clip(y[:nc], 1.0, None) + (u[2] + u[3] * xc + k2 * xc ** 2) ** 2 * sc, 1.0)
        w[nc] = 1.0 / max(y[nc] + float(np.sum((u[2] + u[3] * xw + k2 * xw ** 2) ** 2 * sw)), 1.0)
        M = (A * w[:, None]).T @ A
        new = np.linalg.solve(M, (A * w[:, None]).T @ y)
        step = float(np.max(np.abs(new - u) / np.sqrt(np.diag(np.linalg.inv(M)))))
        u = new
        if not quad and it == 5:                     # the layer stops after six iterations
            break
        if quad and step < 1e-6:
            break
    Cov = np.linalg.inv(M)
    Jb = np.array([0.0, 0.0, sw.sum(), (xw * sw).sum()] + ([(xw ** 2 * sw).sum()] if quad else []))
    return {"u": u, "Cov": Cov, "B": float(Jb @ u), "sB": float(np.sqrt(Jb @ Cov @ Jb)),
            "chi2": float(np.sum(w * (y - A @ u) ** 2)), "ndf": int(A.shape[0] - npar), "step": step}


def binom_fit(x, n, k, deg):
    """kept_i ~ Binomial(all_i, p(x_i)), p a polynomial of degree deg; iterated weighted least squares."""
    m = n > 0
    x, n, k = x[m], n[m], k[m]
    A = np.stack([x ** j for j in range(deg + 1)], axis=-1)
    p = np.full(x.size, k.sum() / n.sum())
    for _ in range(40):
        w = n / np.clip(p * (1.0 - p), 1e-6, None)
        M = (A * w[:, None]).T @ A
        beta = np.linalg.solve(M, (A * w[:, None]).T @ (k / n))
        p = np.clip(A @ beta, 1e-6, 1.0 - 1e-6)
    cov = np.linalg.inv(M)
    chi2 = float(np.sum(w * (k / n - A @ beta) ** 2))
    return beta, cov, chi2, int(x.size - deg - 1)


def reading_one(z, rng):
    c_, win, lo, hi, x = B.masks("J")
    band, use = lo | hi, lo | hi | win
    out = {}
    for i, cell in enumerate(CELLS):
        n, k = z["ss_all"][i, 0].astype(float), z["ss_kept"][i, 0].astype(float)
        b1, c1, chi1, ndf1 = binom_fit(x[use], n[use], k[use], 1)
        b2, c2, chi2, ndf2 = binom_fit(x[use], n[use], k[use], 2)
        rel, rel_e = b2[2] / b2[0], float(np.sqrt(c2[2, 2])) / b2[0]
        bb, cb, _, _ = binom_fit(x[band], n[band], k[band], 1)          # a line fitted on the control bands only
        pred_win = float(np.sum((bb[0] + bb[1] * x[win]) * n[win]))     # what that line expects inside the window
        jac = np.array([n[win].sum(), (x[win] * n[win]).sum()])
        e_pred = float(np.sqrt(jac @ cb @ jac))
        obs = float(k[win].sum())
        fac = obs / pred_win
        e_fac = fac * float(np.sqrt(1.0 / max(obs, 1.0) + (e_pred / pred_win) ** 2))
        out[cell] = {"kept_over_all": float(k[use].sum() / n[use].sum()), "kept_in_range": float(k[use].sum()),
                     "line_chi2": chi1, "line_ndf": ndf1, "parabola_chi2": chi2, "parabola_ndf": ndf2,
                     "line_p0": float(b1[0]), "line_p1": float(b1[1]), "line_relative_slope_per_x": float(b1[1] / b1[0]),
                     "line_relative_slope_per_GeV": float(b1[1] / b1[0] / XUNIT),
                     "relative_slope_per_x": float(b2[1] / b2[0]), "relative_curvature_per_x2": float(rel),
                     "relative_curvature_error": rel_e, "curvature_over_error": float(rel / rel_e),
                     "window_factor": fac, "window_factor_error": e_fac}
    # KQ1: synthetic draws with a known curvature
    pulls = []
    for i, cell in enumerate(CELLS):
        n = z["ss_all"][i, 0].astype(float)
        p0 = max(out[cell]["kept_over_all"], 0.02)
        ptrue = p0 * (1.0 + 0.2 * x - 1.0 * x ** 2)
        for _ in range(50):
            k = rng.binomial(n[use].astype(np.int64), np.clip(ptrue[use], 0, 1)).astype(float)
            b2, c2, _, _ = binom_fit(x[use], n[use], k, 2)
            # delta method for the ratio b2/b0
            g = np.array([-b2[2] / b2[0] ** 2, 0.0, 1.0 / b2[0]])
            pulls.append((b2[2] / b2[0] - (-1.0)) / float(np.sqrt(g @ c2 @ g)))
    pulls = np.array(pulls)
    kq1 = {"n": int(pulls.size), "mean": float(pulls.mean()), "width": float(pulls.std()),
           "pass": bool(0.8 < pulls.std() < 1.2 and abs(pulls.mean()) < 0.3)}
    return out, kq1


def two_stage(rec):
    first = fit_k(rec, float(rec["dw"].sum()) * 0.9, False)
    return fit_k(rec, float(first["u"][0]), False)


def reading_three(z, rng, st, T=400):
    """The kept template as a random thinning of the all template with a straight-line ratio."""
    c_, win, lo, hi, x = B.masks("J")
    use = lo | hi | win
    out, worst = {}, 0.0
    for i, cell in enumerate(CELLS):
        n, k = z["ss_all"][i, 0].astype(float), z["ss_kept"][i, 0].astype(float)
        beta, _, _, _ = binom_fit(x[use], n[use], k[use], 1)
        rec = rec_of("all", cell)
        same = two_stage(rec)
        worst = max(worst, abs(same["B"] / st["all"][cell]["B"] - 1.0))
        pc = np.clip(beta[0] + beta[1] * rec["xc"], 0.0, 1.0)
        pw = np.clip(beta[0] + beta[1] * rec["xw"], 0.0, 1.0)
        Bs, sBs = np.zeros(T), np.zeros(T)
        for t in range(T):
            r2 = dict(rec)
            r2["sc"] = rng.binomial(rec["sc"].astype(np.int64), pc).astype(float)
            r2["sw"] = rng.binomial(rec["sw"].astype(np.int64), pw).astype(float)
            f = two_stage(r2)
            Bs[t], sBs[t] = f["B"], f["sB"]
        ball = st["all"][cell]["B"]
        obs = st["kept"][cell]["B"]
        out[cell] = {"mean_ratio": float(Bs.mean() / ball), "spread_ratio": float(Bs.std() / ball), "spread_B": float(Bs.std()),
                     "observed_ratio": float(obs / ball), "observed_pull": float((obs - Bs.mean()) / Bs.std()),
                     "spread_over_layer_sB": float(Bs.std() / st["kept"][cell]["sB"]), "mean_sB": float(sBs.mean()),
                     "error_of_mean_ratio": float(Bs.std() / ball / np.sqrt(T))}
    return out, {"largest_relative_difference_of_B": worst, "pass": bool(worst < 1e-12)}


def main():
    rng = np.random.default_rng(SEED)
    z = np.load(os.path.join(HERE, "tp_data.npz"))
    rep = {"label": "probe; the two same-sign templates under the rule", "cells": list(CELLS)}
    one, kq1 = reading_one(z, rng)
    rep["reading_1"], rep["KQ1"] = {str(c): one[c] for c in CELLS}, kq1
    st = {v: stored(v) for v in ("all", "kept")}
    two, worst = {}, 0.0
    for v in ("all", "kept"):
        two[v] = {}
        for cell in CELLS:
            rec = rec_of(v, cell)
            first = fit_k(rec, float(rec["dw"].sum()) * 0.9, False)     # the layer's order: two fits, the second
            lin = fit_k(rec, float(first["u"][0]), False)                # with the tail prior at the first's N_m
            for j, name in enumerate(("N_m", "N_c", "k0", "k1")):
                ref = st[v][cell][name]
                worst = max(worst, abs(lin["u"][j] - ref) / max(abs(ref), abs(st[v][cell]["k0"]) if name == "k1" else 1e-300))
            q = fit_k(rec, float(first["u"][0]), True)
            two[v][cell] = {"B_line": lin["B"], "sB_line": lin["sB"], "chi2_line": lin["chi2"], "ndf_line": lin["ndf"],
                            "B_parabola": q["B"], "sB_parabola": q["sB"], "chi2_parabola": q["chi2"], "ndf_parabola": q["ndf"],
                            "k2": float(q["u"][4]), "k2_error": float(np.sqrt(q["Cov"][4, 4])),
                            "k2_over_error": float(q["u"][4] / np.sqrt(q["Cov"][4, 4])), "last_step": q["step"],
                            "t_parabola": float(q["u"][1] / q["u"][0])}
    rep["KQ0"] = {"largest_relative_difference": worst, "pass": bool(worst < 1e-9)}
    twob, sums = {}, {"H_all": 0.0, "H_kept": 0.0}
    for cell in CELLS:
        k2, e2 = two["all"][cell]["k2"], two["all"][cell]["k2_error"]
        exp_kept = st["kept"][cell]["k1"] * one[cell]["line_p1"]
        b, a_all = one[cell]["line_relative_slope_per_x"], st["all"][cell]["k1"] / st["all"][cell]["k0"]
        twob[cell] = {"k2_all": k2, "k2_all_error": e2, "expected_if_kept_is_straight": float(exp_kept),
                      "z_if_all_is_straight": float(k2 / e2), "z_if_kept_is_straight": float((k2 - exp_kept) / e2),
                      "k2_kept": two["kept"][cell]["k2"], "k2_kept_error": two["kept"][cell]["k2_error"],
                      "k2_kept_expected_if_all_is_straight": float(st["kept"][cell]["k0"] * (b * b - a_all * b))}
        sums["H_all"] += twob[cell]["z_if_all_is_straight"] ** 2
        sums["H_kept"] += twob[cell]["z_if_kept_is_straight"] ** 2
    rep["reading_2b"] = {"cells": {str(c): twob[c] for c in CELLS}, "chi2_if_all_is_straight": sums["H_all"],
                         "chi2_if_kept_is_straight": sums["H_kept"], "cells_counted": len(CELLS)}
    rep["reading_2"] = {v: {str(c): two[v][c] for c in CELLS} for v in two}
    gap = {c: st["kept"][c]["B"] / st["all"][c]["B"] for c in CELLS}
    rep["B_kept_over_B_all"] = {str(c): gap[c] for c in CELLS}
    P = {}
    P["PQ1"] = bool(all(one[c]["relative_curvature_per_x2"] < 0 for c in (2, 7, 12, 17))
                    and sum(abs(one[c]["curvature_over_error"]) > 2 for c in (2, 7, 12, 17)) >= 2)
    P["PQ2"] = bool(all(abs(one[c]["window_factor"] / gap[c] - 1.0) < 0.03 for c in (2, 3, 7, 8)))
    moved = [(two["all"][c]["B_parabola"] - st["all"][c]["B"]) / (st["kept"][c]["B"] - st["all"][c]["B"]) for c in (2, 7, 12, 17)]
    rep["all_parabola_move_as_share_of_gap"] = dict(zip(("2", "7", "12", "17"), moved))
    P["PQ3"] = bool(sum(m > 1.0 / 3.0 for m in moved) >= 3)
    P["PQ4"] = bool(sum(abs(two["kept"][c]["k2_over_error"]) < 2 for c in CELLS) >= 6)
    three, kq2 = reading_three(z, rng, st)
    rep["reading_3"], rep["KQ2"] = {str(c): three[c] for c in CELLS}, kq2
    P["PQ5"] = bool(sum(abs(three[c]["observed_pull"]) < 2 for c in CELLS) >= 7)
    P["PQ6"] = bool(all(three[c]["spread_over_layer_sB"] > 0.8 for c in (2, 7)))
    P["PQ7"] = bool(all(abs(three[c]["mean_ratio"] - 1.0) < 0.02 for c in (2, 3, 7, 8)))
    rep["predictions"] = P
    hdr = "%-26s" + " %9s" * 8
    row = lambda name, f: print(hdr % ((name,) + tuple(f(c) for c in CELLS)))
    print(hdr % (("cell",) + CELLS))
    print("--- reading 1: the same-sign pairs alone (kept / all against mass, 2.70 to 3.50)")
    row("kept / all", lambda c: "%.4f" % one[c]["kept_over_all"])
    row("kept pairs in range", lambda c: "%.0f" % one[c]["kept_in_range"])
    row("line chi2 (ndf %d)" % one[2]["line_ndf"], lambda c: "%.1f" % one[c]["line_chi2"])
    row("parabola chi2", lambda c: "%.1f" % one[c]["parabola_chi2"])
    row("line: relative slope per x", lambda c: "%+.3f" % one[c]["line_relative_slope_per_x"])
    row("line: relative slope /GeV", lambda c: "%+.2f" % one[c]["line_relative_slope_per_GeV"])
    row("parabola: curvature per x2", lambda c: "%+.2f" % one[c]["relative_curvature_per_x2"])
    row("  its error", lambda c: "%.2f" % one[c]["relative_curvature_error"])
    row("  over error", lambda c: "%+.2f" % one[c]["curvature_over_error"])
    row("window factor", lambda c: "%.3f" % one[c]["window_factor"])
    row("  its error", lambda c: "%.3f" % one[c]["window_factor_error"])
    row("B(kept) / B(all), layers", lambda c: "%.3f" % gap[c])
    print("KQ1 " + json.dumps(kq1))
    print("--- reading 2: the layer's fit with k2 (opposite-sign control bins)")
    for v in ("all", "kept"):
        row(v + " B line", lambda c: "%.0f" % two[v][c]["B_line"])
        row(v + " B parabola", lambda c: "%.0f" % two[v][c]["B_parabola"])
        row(v + "   its error", lambda c: "%.0f" % two[v][c]["sB_parabola"])
        row(v + " parabola / line", lambda c: "%.3f" % (two[v][c]["B_parabola"] / two[v][c]["B_line"]))
        row(v + " k2 / error", lambda c: "%+.2f" % two[v][c]["k2_over_error"])
        row(v + " chi2 line", lambda c: "%.1f" % two[v][c]["chi2_line"])
        row(v + " chi2 parabola", lambda c: "%.1f" % two[v][c]["chi2_parabola"])
        row(v + " t parabola", lambda c: "%.3f" % two[v][c]["t_parabola"])
    print("KQ0 " + json.dumps(rep["KQ0"]))
    print("--- reading 2b: which template has the straight line (the all template's k2 against two expectations)")
    row("k2(all)", lambda c: "%+.3f" % twob[c]["k2_all"])
    row("  its error", lambda c: "%.3f" % twob[c]["k2_all_error"])
    row("expected if kept is straight", lambda c: "%+.3f" % twob[c]["expected_if_kept_is_straight"])
    row("z if all is straight", lambda c: "%+.2f" % twob[c]["z_if_all_is_straight"])
    row("z if kept is straight", lambda c: "%+.2f" % twob[c]["z_if_kept_is_straight"])
    row("k2(kept)", lambda c: "%+.2f" % twob[c]["k2_kept"])
    row("  its error", lambda c: "%.2f" % twob[c]["k2_kept_error"])
    row("expected if all is straight", lambda c: "%+.2f" % twob[c]["k2_kept_expected_if_all_is_straight"])
    print("chi2 over eight cells: all straight %.1f, kept straight %.1f" % (sums["H_all"], sums["H_kept"]))
    print("all: parabola's move as a share of the gap to kept (cells 2, 7, 12, 17): " + " ".join("%+.2f" % m for m in moved))
    print("--- reading 3: the kept template replaced by random thinnings of the all template (straight-line ratio)")
    row("thinnings' mean B / B(all)", lambda c: "%.3f" % three[c]["mean_ratio"])
    row("thinnings' spread / B(all)", lambda c: "%.3f" % three[c]["spread_ratio"])
    row("observed B(kept) / B(all)", lambda c: "%.3f" % three[c]["observed_ratio"])
    row("observed, in spreads", lambda c: "%+.2f" % three[c]["observed_pull"])
    row("spread / layer's sB(kept)", lambda c: "%.2f" % three[c]["spread_over_layer_sB"])
    row("mean sB of the thinnings", lambda c: "%.0f" % three[c]["mean_sB"])
    row("spread of B (pairs)", lambda c: "%.0f" % three[c]["spread_B"])
    print("KQ2 " + json.dumps(kq2))
    print("predictions " + json.dumps(P))
    json.dump(rep, open(os.path.join(HERE, "tp_template.json"), "w", encoding="utf-8"), indent=1, default=float)


if __name__ == "__main__":
    main()
