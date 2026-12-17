# -*- coding: utf-8 -*-
"""The scale's own prior in step two of the network route.

Decision (Ziqing 2026-12-04): "先验可以放宽" -- the scale may get a wide prior of its own (my proposal of 2026-12-03).
How wide and in which form is my technical choice (Fable); reason, source, effect and check are in NOTE.md.
Label: probe; my implementation, no second implementation.  Data readings made with it are not results.

What was wrong.  In step two the field E(eta, phi) carries two things: the phi structure and, as its average over
phi, the scale at each eta.  Its prior was taken over from version 1 of the route (nw_closed_form.priors), where the
rows could not see the phi-independent part at all: 2e-3 on the average of each of the 8 x 12 coarse cells, and a
smoothness term on the differences of neighbouring fine cells.  On the average over phi these two terms act as
    level   2e-3 / sqrt(12) = 5.8e-4 on each coarse eta bin; all eight together 2e-3 / sqrt(96) = 2.04e-4
    steps   2e-3 x (0.1 / (0.6 ell)) / sqrt(96) = 1.36e-4 per 0.1 in eta (ell = 0.25)
Neither number was chosen for the scale.  The data read a common scale of 1.0e-3, 4.9 widths out; in the closed world
the step of the truth at |eta| = 1.2 is smoothed by +-0.25 posterior errors (nt_closed.json, W1).

The rule.  The average of E over phi gets the SAME FORM of prior as the two other phi-independent fields of step
two, K and L (ns_step2.prior):
    level   the average over each coarse eta bin (6 fine rows):  0 +- sigma, the 8 bins independent
    steps   the difference of neighbouring fine eta rows:        0 +- sigma x 0.1 / (0.6 ell)
with sigma = 2e-3, the frozen prior of the twelve-parameter scale (decision record 2026-11-22: for a parameter the
data determine, a prior not narrower than 10 times the data's precision; value 2e-3).
Untouched: the prior of the phi structure (what is left of E after its average over phi is taken out of every fine
eta row), and the priors of O, K and L.

How.  With v_i the average over phi of fine eta row i and u_b the average of the six v_i of coarse bin b, the old
matrix contains exactly
    (12 / sE^2) sum_b u_b u_b^T                              (the 12 coarse cells of a bin share their mean)
    (96 w_eta) sum_i (v_{i+1} - v_i)(v_{i+1} - v_i)^T        (the 96 columns share the difference of the row means)
with sE = 2e-3 and w_eta = 1 / (sE 0.1 / (0.6 ell))^2.  These two are subtracted and the rule's two terms are added.

Known answers (written before the first run, 2026-12-04):
  KP1  identity: the rule's two terms with s_level = sE / sqrt(12) and s_step = sE (0.1 / (0.6 ell)) / sqrt(96) give
       back the old matrix, largest |difference| below 1e-9 of the largest element.
  KP2  phi structure untouched: for random E with zero mean over phi in every fine eta row, x^T P x is the same under
       the old and the new matrix to 1e-10 (relative).
  KP3  a pure profile E_ij = m_i gives x^T P x = sum_b mean_b(m)^2 / sigma^2 + sum_i (m_{i+1} - m_i)^2 / s_step^2 to
       1e-10 (relative).
  KP4  the blocks of O, K, L and every element coupling them are bit for bit those of the old matrix.
  KP5  the new matrix is positive definite (Cholesky succeeds).
Predictions (2026-12-04, before the numbers; probability):
  PP1 (0.8) the prior sd of the scale in a coarse eta bin comes out at 1.45e-3 to 1.75e-3 (K and L, same form: 0.73
            to 0.86 of their sigma).
  PP2 (0.6) the prior sd of the scale common to the 8 bins comes out at 0.55e-3 to 0.80e-3.
usage: python -B sp_prior.py   -> sp_prior.json   (GPU for the solves; no pairs are read)
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROBES, "2026-12-04_network_step2_direction_term"))
sys.stdout.reconfigure(encoding="utf-8")
import nt_model as M  # noqa: E402

S2, ND = M.S2, M.ND
DEV, F64 = S2.DEV, S2.F64
NEg, NPg, NG, NU = S2.NEg, S2.NPg, S2.NG, S2.NU
SE, DE = 2e-3, 0.1                      # nw_closed_form.priors: sE, de
SIGMA = 2e-3                            # the rule's sigma: the frozen prior of the twelve-parameter scale
OLD_PRIOR, OLD_FUNCTIONALS = S2.prior, S2.functionals
NAMES = ["scale %d" % b for b in range(8)] + ["phi-mean of O %d" % b for b in range(8)] + ["K %d" % b for b in range(8)] + ["L %d" % b for b in range(8)] + \
        ["common d"] + ["d %d - d %d" % (b + 1, b) for b in range(7)] + ["common scale"] + ["scale %d - scale %d" % (b + 1, b) for b in range(7)]


def row_means():
    """V (48, NG): v_i, the average over phi of fine eta row i of E;  U (8, NG): u_b, the average over coarse bin b."""
    V = np.zeros((NEg, NG))
    for i in range(NEg):
        V[i, i * NPg:(i + 1) * NPg] = 1.0 / NPg
    U = V.reshape(8, 6, NG).mean(axis=1)
    return V, U


def old_widths(ell):
    """What the old matrix puts on the average over phi: sd of a coarse bin's level, sd of a step between fine rows."""
    return SE / np.sqrt(12.0), SE * DE / (0.6 * ell) / np.sqrt(float(NPg))


def rule_widths(ell, sigma=SIGMA):
    return sigma, sigma * DE / (0.6 * ell)


def matrix(ell, s_level, s_step):
    """The old prior matrix with its two terms on the average of E over phi replaced by (s_level, s_step).  numpy (NU, NU)."""
    P = OLD_PRIOR(ell).cpu().numpy()
    V, U = row_means()
    D = V[1:] - V[:-1]
    l0, t0 = old_widths(ell)
    P[:NG, :NG] += (1.0 / s_level ** 2 - 1.0 / l0 ** 2) * (U.T @ U) + (1.0 / s_step ** 2 - 1.0 / t0 ** 2) * (D.T @ D)
    return P


def wide(ell, sigma=SIGMA):
    return torch.as_tensor(matrix(ell, *rule_widths(ell, sigma)), dtype=F64, device=DEV)


def functionals():
    """The 40 rows of ns_step2.functionals, then the scale common to the 8 bins and the 7 differences of neighbouring bins."""
    A = OLD_FUNCTIONALS()
    extra = torch.cat([A[0:8].mean(dim=0, keepdim=True), A[1:8] - A[0:7]])
    return torch.cat([A, extra])


def install(kind="wide"):
    """Point ns_step2 at the prior ('old' or 'wide') and at the 48 functionals; solve() and summ() read both by name."""
    assert kind in ("old", "wide")
    S2.prior = OLD_PRIOR if kind == "old" else wide
    S2.functionals = functionals
    return kind


def prior_sd(P):
    A = functionals()
    return torch.sqrt(torch.diagonal(A @ torch.linalg.solve(P, A.T))).cpu().numpy()


def main():
    ell = S2.ELL
    out = {"label": "probe; the scale's own prior in step two", "ell": ell, "sigma": SIGMA,
           "old_widths_on_the_phi_average": dict(zip(("level_per_coarse_bin", "step_per_fine_row"), old_widths(ell))),
           "rule_widths": dict(zip(("level_per_coarse_bin", "step_per_fine_row"), rule_widths(ell)))}
    Po = OLD_PRIOR(ell).cpu().numpy()
    Pn = matrix(ell, *rule_widths(ell))
    K = out["known_answers"] = {}
    back = matrix(ell, *old_widths(ell))
    kp1 = float(np.abs(back - Po).max() / np.abs(Po).max())
    K["KP1"] = {"largest_relative_difference": kp1, "pass": bool(kp1 < 1e-9)}
    del back
    rng = np.random.default_rng(20261841)
    worst = 0.0
    for _ in range(5):
        e = rng.normal(0.0, 1e-3, (NEg, NPg))
        e -= e.mean(axis=1, keepdims=True)
        x = np.zeros(NU)
        x[:NG] = e.reshape(-1)
        a, b = float(x @ (Po @ x)), float(x @ (Pn @ x))
        worst = max(worst, abs(a - b) / a)
    K["KP2"] = {"largest_relative_difference": worst, "pass": bool(worst < 1e-10)}
    s_l, s_s = rule_widths(ell)
    worst = 0.0
    for _ in range(5):
        m = rng.normal(0.0, 1e-3, NEg)
        x = np.zeros(NU)
        x[:NG] = np.repeat(m, NPg)
        want = float((m.reshape(8, 6).mean(axis=1) ** 2).sum() / s_l ** 2 + (np.diff(m) ** 2).sum() / s_s ** 2)
        worst = max(worst, abs(float(x @ (Pn @ x)) - want) / want)
    K["KP3"] = {"largest_relative_difference": worst, "pass": bool(worst < 1e-10)}
    K["KP4"] = {"pass": bool(np.array_equal(Pn[NG:, :], Po[NG:, :]) and np.array_equal(Pn[:, NG:], Po[:, NG:]))}
    Pt = torch.as_tensor(Pn, dtype=F64, device=DEV)
    try:
        torch.linalg.cholesky(Pt)
        K["KP5"] = {"pass": True}
    except Exception as e:                                          # noqa: BLE001
        K["KP5"] = {"pass": False, "error": str(e)[:200]}
    sd_old = prior_sd(torch.as_tensor(Po, dtype=F64, device=DEV))
    sd_new = prior_sd(Pt)
    out["prior_sd"] = {n: {"old": float(a), "wide": float(b)} for n, a, b in zip(NAMES, sd_old, sd_new)}
    T = out["predictions"] = {}
    T["PP1"] = {"scale_per_bin": [float(v) for v in sd_new[0:8]], "hit": bool(np.all((sd_new[0:8] >= 1.45e-3) & (sd_new[0:8] <= 1.75e-3)))}
    T["PP2"] = {"common_scale": float(sd_new[40]), "hit": bool(0.55e-3 <= sd_new[40] <= 0.80e-3)}
    unchanged = float(np.max(np.abs(sd_new[8:40] / sd_old[8:40] - 1.0)))
    out["largest_relative_change_of_the_prior_sd_of_the_32_other_functionals"] = unchanged
    json.dump(out, open(os.path.join(HERE, "sp_prior.json"), "w", encoding="utf-8"), indent=1)
    print("known answers: " + json.dumps(K))
    print("prior sd [1e-3]   scale per bin: old %s | wide %s" % (" ".join("%.3f" % (1e3 * v) for v in sd_old[0:8]), " ".join("%.3f" % (1e3 * v) for v in sd_new[0:8])))
    print("                  common scale:  old %.4f | wide %.4f" % (1e3 * sd_old[40], 1e3 * sd_new[40]))
    print("                  neighbouring differences: old %s | wide %s" % (" ".join("%.3f" % (1e3 * v) for v in sd_old[41:48]), " ".join("%.3f" % (1e3 * v) for v in sd_new[41:48])))
    print("the 32 other functionals: largest relative change of the prior sd %.2e" % unchanged)
    print("predictions: " + json.dumps(T))


if __name__ == "__main__":
    main()
