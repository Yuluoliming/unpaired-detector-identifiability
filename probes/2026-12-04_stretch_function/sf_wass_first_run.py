# -*- coding: utf-8 -*-
"""Would a Wasserstein-type loss on the mass spectra do as well as the binned chi2?  (probe; CPU, closed linear world)

Label: probe; my implementation (Fable), no second implementation.  Sandbox numbers, not results.
Why: Ziqing's question (2026-12-04): does the MLP-like structure still use OTUS's Wasserstein loss?  The answer in
words is in NOTE.md.  This script puts one number on the part of it that can be measured: how well each loss
determines the stretch function's slopes from the same pseudo-data.

World: the linearised model of the data fit around its last base (shares f0 + Jf delta, sf_fit.py), truth delta = 0,
the data's own nuisances (N, k0, k1 per cell) and same-sign templates, noise of the fit's own variance (expected
counts, template counts, model statistics).  Nothing here touches the real data's bins.
Estimators, on the same replicas:
  chi2     sf_fit.solve_lin, prior width s_lam = 10 (wide), no trust term: the fit as it is used
  W1       per cell, the L1 distance between the cumulative normalised spectra of (data minus background) and of
           the model; this is the 1-Wasserstein distance of the two binned mass distributions.  Cells weighted by
           their signal counts.  Minimised by iteratively reweighted least squares.  The background is given to it
           (the true k0, k1): the loss has no nuisance of its own.  The four shifts are free as in the chi2 fit.
  Cramer   the same with the L2 distance of the cumulative spectra (the 1D energy distance; closed form).
Read: for each ln slope, the scatter of the estimate over the replicas under W1 and Cramer divided by the scatter
under chi2 (1 = as good).  Only slopes the chi2 fit determines from the data (scatter below SEL) are compared.
A small ridge (1e-8 of the largest diagonal) keeps the undetermined directions of the distance fits finite.

Known answer KW (gates): without noise the two distance estimators return delta = 0 to 1e-6 (largest |estimate| of
a ln slope).  The chi2 fit's estimate without noise is not exactly 0 (its prior of the common level is centred on a
slope of 1, the truth is 1 + kappa); it is reported, and every estimator's own no-noise estimate is subtracted.
Predictions, written before the run (2026-12-04; probabilities mine):
  PW1 (0.7)  median over the compared slopes of scatter(W1) / scatter(chi2) is above 1.3.
  PW2 (0.6)  Cramer is worse than W1 for the core slopes (median ratio higher), because it weighs the tails of the
             cumulative difference more.
  PW3 (0.6)  no compared slope has a ratio below 0.95 for either distance (the chi2 fit is the efficient one).
usage: python -B sf_wass.py N [replicas]   (N: the finite-difference pass whose linearisation is used) -> sf_wass.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
import sf_fit as F  # noqa: E402
import sf_par as P  # noqa: E402

SEL = 0.10          # compare slopes whose chi2 scatter is below this (ln slope)


def cum_rows(cells, lm, nuis, data):
    """Rows a - B delta of the cumulative differences, per cell weights N_c.  a: data's cumulative normalised signal
    minus the model's at the base; B: the cumulative of the Jacobian."""
    a, Bm, w = [], [], []
    for cl, d, p, f0, Jf in zip(cells, data, nuis, lm["f0"], lm["Jf"]):
        s = d - (p[1] + p[2] * cl["x"]) * cl["ss"]
        s = s / s.sum()
        a.append(np.cumsum(s - f0)[:-1])
        Bm.append(np.cumsum(Jf, axis=0)[:-1])
        w.append(np.full(f0.size - 1, p[0]))
    return np.concatenate(a), np.concatenate(Bm, axis=0), np.concatenate(w)


def fit_distance(a, Bm, w, kind):
    ridge = 1e-8
    def wls(wt):
        A = Bm.T @ (Bm * wt[:, None])
        A = A + ridge * np.max(np.diag(A)) * np.eye(A.shape[0])
        return np.linalg.solve(A, Bm.T @ (wt * a))
    delta = wls(w)
    if kind == "cramer":
        return delta
    for _ in range(200):                                         # L1 by iteratively reweighted least squares
        r = a - Bm @ delta
        new = wls(w / np.maximum(np.abs(r), 1e-9))
        if np.max(np.abs(new - delta)) < 1e-9:
            delta = new
            break
        delta = new
    return delta


def main():
    n = int(sys.argv[1])
    nrep = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    npz = np.load(os.path.join(HERE, "sf_out_jac%d.npz" % n))
    spec = F.J(os.path.join(HERE, "sf_in_jac%d.json" % n))
    lam0, th0 = np.array(spec["points"]["base"]["lam"]), np.array(spec["points"]["base"]["theta"])
    cells = F.load_cells()
    lm = F.build_lm(cells, npz)
    nuis = [F.cell_fit(cl, f, v, "fit")[0] for cl, f, v in zip(cells, lm["f0"], lm["vf"])]
    rng = np.random.default_rng(20261204)

    def world(noise):
        out = []
        for cl, p, f0, vf in zip(cells, nuis, lm["f0"], lm["vf"]):
            k = p[1] + p[2] * cl["x"]
            mu = p[0] * f0 + k * cl["ss"]
            if noise:
                mu = mu + rng.standard_normal(mu.size) * np.sqrt(np.maximum(mu, 1.0) + k * k * cl["ss"] + p[0] ** 2 * vf)
            c2 = dict(cl)
            c2["d"] = mu
            out.append(c2)
        return out

    def three(pc):
        e = {"chi2": F.solve_lin(pc, lm, lam0, th0, 10.0, trust=False)["delta"]}
        a, Bm, w = cum_rows(cells, lm, nuis, [c["d"] for c in pc])
        e["W1"], e["cramer"] = fit_distance(a, Bm, w, "w1"), fit_distance(a, Bm, w, "cramer")
        return e

    e0 = three(world(False))
    # the chi2 fit's wide prior is centred on lam = 0, so its no-noise estimate is not exactly 0: compare to the solve at truth
    kw = {k: float(np.max(np.abs(v[:P.NLAM]))) for k, v in e0.items()}
    out = {"label": "probe; chi2 against Wasserstein-type distances on the linearised closed world", "replicas": nrep, "pass_used": n,
           "KW": {"largest_abs_estimate_without_noise": kw, "pass": bool(kw["W1"] < 1e-6 and kw["cramer"] < 1e-6)}}
    print("KW  largest |estimate| without noise: " + "  ".join("%s %.2e" % kv for kv in kw.items()) + "   (%s)" % ("pass" if out["KW"]["pass"] else "FAIL"))
    if not out["KW"]["pass"]:
        json.dump(out, open(os.path.join(HERE, "sf_wass.json"), "w", encoding="utf-8"), indent=1)
        raise SystemExit("KNOWN ANSWER FAILED: stop.")
    est = {k: [] for k in e0}
    for i in range(nrep):
        e = three(world(True))
        for k in est:
            est[k].append(e[k] - e0[k])
    sd = {k: np.std(np.array(v), axis=0, ddof=1) for k, v in est.items()}
    names = P.lam_names()
    pick = [i for i in range(P.NLAM) if sd["chi2"][i] < SEL]
    out["compared"] = {names[i]: {"chi2": float(sd["chi2"][i]), "W1_over_chi2": float(sd["W1"][i] / sd["chi2"][i]),
                                  "cramer_over_chi2": float(sd["cramer"][i] / sd["chi2"][i])} for i in pick}
    r1 = np.array([sd["W1"][i] / sd["chi2"][i] for i in pick])
    r2 = np.array([sd["cramer"][i] / sd["chi2"][i] for i in pick])
    core = [j for j, i in enumerate(pick) if i % P.NK == 0]
    out["summary"] = {"n_compared": len(pick), "median_W1_over_chi2": float(np.median(r1)), "median_cramer_over_chi2": float(np.median(r2)),
                      "range_W1": [float(r1.min()), float(r1.max())], "range_cramer": [float(r2.min()), float(r2.max())],
                      "core_median_W1": float(np.median(r1[core])) if core else None, "core_median_cramer": float(np.median(r2[core])) if core else None}
    for i in pick:
        print("   %-26s scatter chi2 %.4f   W1 x%.2f   Cramer x%.2f" % (names[i], sd["chi2"][i], sd["W1"][i] / sd["chi2"][i], sd["cramer"][i] / sd["chi2"][i]))
    print("summary: " + json.dumps(out["summary"]))
    out["PW1"] = {"hit": bool(np.median(r1) > 1.3)}
    out["PW2"] = {"hit": bool(core and np.median(r2[core]) > np.median(r1[core]))}
    out["PW3"] = {"hit": bool(min(r1.min(), r2.min()) >= 0.95)}
    for k in ("PW1", "PW2", "PW3"):
        print(k, json.dumps(out[k]))
    json.dump(out, open(os.path.join(HERE, "sf_wass.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
