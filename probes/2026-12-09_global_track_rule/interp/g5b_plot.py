# -*- coding: utf-8 -*-
"""5(b) probe: per-cell delta (new fields, model N) against the cell's mean |dphi| and softer pT (generated kinematics, g5b_kin_*.json).
Fits delta = a + b x with x = 1/|dphi| and x = 1/pT_soft over the 24 cells (J/psi, psi(2S), Upsilon(1S)); cells at a fit bound are left out (as the combined values do).
Predictions A1/A2/A3 are judged by: chi2/ndf < 1.5 and |slope| > 2.5 sigma of the straight line in x."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = json.load(open("gi_fit_results_p1.json"))["configurations"]
src = {"J/psi": ("Jpsi", "Jpsi|rule, SS all"), "psi(2S)": ("psi2S", "psi2S|rule, SS all"), "Upsilon(1S)": ("Y1S", "Ups|glob, SS all|weighted, reference N")}
pts = []
for lab, (ln, cfg) in src.items():
    k = json.load(open("g5b_kin_%s.json" % ln))["cells"]; r = R[cfg]; ex = set(r["excluded_cells"])
    for c, d in r["variants"]["N"]["cells"].items():
        if c in ex: continue
        pts.append((lab, int(c), d["delta1e4"], d["err_delta1e4"], k[c]["mean_abs_dphi"], k[c]["mean_softer_pt"]))
out = {"label": "probe; exploratory", "points": [dict(zip(("res", "cell", "delta1e4", "err", "mean_abs_dphi", "softer_pt"), p)) for p in pts], "fits": {}}
cols = {"J/psi": "C0", "psi(2S)": "C1", "Upsilon(1S)": "C3"}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for j, (name, xi) in enumerate((("|dphi|", 4), ("softer pT (GeV)", 5))):
    x = np.array([1.0 / p[xi] for p in pts]); y = np.array([p[2] for p in pts]); e = np.array([p[3] for p in pts])
    A = np.vstack([np.ones_like(x), x]).T; W = 1 / e ** 2
    cov = np.linalg.inv((A * W[:, None]).T @ A); co = cov @ (A * W[:, None]).T @ y
    chi = float((W * (y - A @ co) ** 2).sum()); ndf = len(y) - 2
    c0 = float((W * (y - np.average(y, weights=W)) ** 2).sum())
    out["fits"][name] = {"intercept": co[0], "slope_per_inverse_x": co[1], "slope_err": float(np.sqrt(cov[1, 1])), "slope_sigma": float(co[1] / np.sqrt(cov[1, 1])),
                         "chi2": chi, "ndf": ndf, "chi2_constant": c0, "ndf_constant": len(y) - 1}
    print(name, out["fits"][name])
    for lab in cols:
        s = [i for i, p in enumerate(pts) if p[0] == lab]
        ax[j].errorbar([pts[i][xi] for i in s], y[s], e[s], fmt="o", color=cols[lab], label=lab)
    xs = np.linspace(min(p[xi] for p in pts), max(p[xi] for p in pts), 100)
    ax[j].plot(xs, co[0] + co[1] / xs, "k--", lw=1, label="line in 1/x: chi2/ndf %.1f, slope %.1f sigma" % (chi / ndf, co[1] / np.sqrt(cov[1, 1])))
    ax[j].set_xlabel("cell mean " + name + " (generated kinematics, template weights)"); ax[j].set_ylabel("peak shift delta (1e-4), model N, new fields")
    if j == 0: ax[j].set_xscale("log")
    ax[j].legend(fontsize=7)
fig.suptitle("probe: delta per cell vs |dphi| and softer pT (rule OS + all SS data for the Upsilon; cells at a fit bound left out)", fontsize=9)
fig.tight_layout(); fig.savefig("../../../figures/2026-12-09_global_track_rule/delta_vs_dphi_and_pt.png", dpi=130)
json.dump(out, open("g5b_fits.json", "w"), indent=1, default=float)
