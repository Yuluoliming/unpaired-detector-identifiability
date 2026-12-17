# -*- coding: utf-8 -*-
"""Assemble ksyst_table2.json and the figure from ksyst2_rows.json and ksyst2_extra.json.  Probe, sandbox."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
V4 = os.path.dirname(HERE)
R = json.load(open(os.path.join(HERE, "ksyst2_rows.json"), encoding="utf-8"))
X = json.load(open(os.path.join(HERE, "ksyst2_extra.json"), encoding="utf-8"))
FIG = os.path.join(V4, "..", "..", "figures", "2026-12-04_twelve_parameters_under_the_rule", "systematic_table4_zh.png")
KB = json.load(open(os.path.join(V4, "kbase4_Vzh.json"), encoding="utf-8"))
NAMES = R["names"]
SIG = np.array(R["sigma"])
PRIOR = np.array([0.002, 0.15, 0.002, 0.002, 0.002, 0.003, 0.002, 0.15, 0.008, 0.008, 0.02, 0.003])
tier = lambda v: "data" if v <= 0.316 else ("prior" if v >= 0.949 else "partial")
q = lambda a, b: np.sqrt(np.array(a) ** 2 + np.array(b) ** 2)
rows = R["rows_entry_sigma"]
E = {}
E["yield"] = q(rows["yield"]["Z"], rows["yield"]["J"])
E["tail"] = q(rows["tail"]["Z"], rows["tail"]["J"])
E["bg_stat"] = q(rows["bg_stat"]["Z"], rows["bg_stat"]["J"])
E["bg_method"] = np.array(rows["bg_method"]["J"])             # Z: lever only, no entry
E["eps_truth"] = q(rows["eps_truth"]["Z"], rows["eps_truth"]["J"])
E["bg_shape"] = np.array(X["k2"]["entry_sigma"])
E["class"] = np.array(X["class"]["entry_sigma"])
firm = ["yield", "tail", "bg_stat", "bg_method", "eps_truth"]
ub = ["bg_shape", "class"]
syst_firm = np.sqrt(sum(E[k] ** 2 for k in firm))
syst_all = np.sqrt(sum(E[k] ** 2 for k in firm + ub))
lever = {"low_tail": q(rows["low_tail_lever"]["J"], rows["low_tail_lever"]["Z"])}
syst_lev = np.sqrt(syst_all ** 2 + lever["low_tail"] ** 2)
tot = lambda s: np.sqrt(1 + s ** 2) * SIG
out = {"label": "probe, sandbox; systematic table, fit version 4, joint fit, baseline kbase4_Vzh.json (2026-12-04)", "names": NAMES,
       "baseline": "kbase4_Vzh.json; refits' own reference " + str(R["ref_chi2"]),
       "low_tail_lever": "dropped on 2026-12-04: kwin_tail.json was measured against a model that no longer exists", "statistical_sigma": SIG.tolist(), "prior": PRIOR.tolist(),
       "entries_sigma": {k: v.tolist() for k, v in E.items()}, "entries_per_resonance": rows,
       "levers_not_in_sum": {"low_tail_carried_old_delta_c": lever["low_tail"].tolist(),
                             "bg_method_Z_per_1pct_B": rows["bg_method"]["Z"], "tail_legacy_pairs_added": rows["tail_legacy"],
                             "eps_prior_diag": R["eps_prior_diag"]},
       "rows_in_firm_sum": firm, "rows_upper_bound": ub,
       "syst_over_stat_firm": syst_firm.tolist(), "syst_over_stat_all": syst_all.tolist(),
       "syst_over_stat_with_lever": syst_lev.tolist(),
       "rho_stat": (SIG / PRIOR).tolist(), "tier_stat": [tier(v) for v in SIG / PRIOR],
       "rho_total_firm": (tot(syst_firm) / PRIOR).tolist(), "tier_total_firm": [tier(v) for v in tot(syst_firm) / PRIOR],
       "rho_total_all": (tot(syst_all) / PRIOR).tolist(), "tier_total_all": [tier(v) for v in tot(syst_all) / PRIOR],
       "rho_total_with_lever": (tot(syst_lev) / PRIOR).tolist(), "tier_total_with_lever": [tier(v) for v in tot(syst_lev) / PRIOR],
       "known_answers": {"KA": R["KA"], "KB": R["KB"], "KB1_k2": [X["KB1_residual_difference"], X["KB1_fit_k2_off_dtheta_sigma"]],
                         "KB2_class": [X["KB2_tied_dtheta_sigma"], X["KB2_start_chi2_identity"]],
                         "KC_ratio_max": {k: max(v) for k, v in R["KC_ratio"].items()}},
       "k2": X["k2"], "class": X["class"], "class_move_over_floor": X["class_move_over_floor"],
       "inventory": [
           ["floor", 1, "obsolete: the mean floors are gone (D3); the rows carry the model's measured errors instead"],
           ["yield", 4, "redone: sigma_delta 5 per cent and free against 20/30 per cent, per resonance, joint = quadrature (assumed bracket)"],
           ["tail", 4, "redone: tail row centre moved +-1 row sigma (0.20 N_m0, assumed); the old row added +-0.2 N_m signal pairs to the window, also run (tail_legacy, not in sum)"],
           ["bg_stat", 4, "redone: +-sB background pairs (measured sB, K1b factor in)"],
           ["charge", 2, "absorbed: the charge row's variance is the measured one (kcharge) and the model's charge sampling + derivative errors are in the window covariance"],
           ["eps (truth 3 MeV)", 4, "redone: data window mean +-3 MeV x d mean/d eps (assumed 3 MeV, the prior width)"],
           ["bg_method", 4, "redone: J/psi +-8 per cent of B (assumed, old size); Z: +-1 per cent of B reported as a lever per 1 per cent, no entry (no measured size)"],
           ["bg_method_lever", 4, "diagnostic, see bg_method"],
           ["weight J", 2, "absorbed: W2 - W1 weight choice, sampling error and derivative-table noise are window-covariance terms (D3)"],
           ["weight Z", 5, "the A x T x U weight is now the nominal model, so the old row is obsolete; the errors of T and U are not propagated (rebuild2: no weight term for Z): needs the T, U tables' covariance and re-weighting of the Z pool (kernel pass)"],
           ["bg_shape", 4, "redone: free k2 per cell, both resonances, 77 parameters; one-sided upper bound"],
           ["eps_free_diag", 4, "diagnostic redone: eps prior 1 MeV and 30 MeV against 3 MeV"],
           ["truth J (spectrum weight)", 5, "needs a kernel pass on the new J/psi table with the spectrum weight's three directions (norm, index, curvature) moved by their measured 1 sigma (kspec_sigma.json), re-weighting the JPG2 pool"],
           ["truth Z (ATLAS angular coefficients)", 3, "void: rests on the old unweighted Z model/withdrawn probes; redo needs a kernel pass on the weighted Z pool with each A_i moved by its error"],
           ["class", 4, "redone: {a,c,d} of both groups free per resonance, 70 parameters, prior once per fitted value; upper bound"],
           ["u_boundary", 3, "void: probe projection on the old model's sensitivity matrix; redo needs a Z table weighted with the 25 GeV U boundary (kernel pass)"],
           ["low_tail", 5, "needs a core-window kernel pass of the new J/psi table to measure Delta_c; a lever with the OLD Delta_c is given (not in sum): its 20 sigma shows the model no longer absorbs it with a floor"],
           ["pool", 2, "absorbed: the model's sampling-error term"],
           ["deriv", 2, "absorbed: the derivative-table noise term"]]}
json.dump(out, open(os.path.join(HERE, "ksyst_table2.json"), "w", encoding="utf-8"), indent=1)
pr = lambda n, v: print("%-12s" % n + "".join("%8.2f" % x for x in v))
print("%-12s" % "" + "".join("%8s" % n.replace("_g", "/") for n in NAMES))
for k in firm + ub:
    pr(k, E[k])
pr("sum firm", syst_firm); pr("sum all", syst_all); pr("lowtail lev", lever["low_tail"]); pr("sum+lever", syst_lev)
print("rho stat  ", " ".join("%.3f" % v for v in SIG / PRIOR), [tier(v) for v in SIG / PRIOR])
print("rho firm  ", " ".join("%.3f" % v for v in tot(syst_firm) / PRIOR), out["tier_total_firm"])
print("rho all   ", " ".join("%.3f" % v for v in tot(syst_all) / PRIOR), out["tier_total_all"])
print("rho lever ", " ".join("%.3f" % v for v in tot(syst_lev) / PRIOR), out["tier_total_with_lever"])
print("Z bg_method lever per 1% B max", max(rows["bg_method"]["Z"]))
print("eps prior diag sigma(a_g0) ratio tight/free", R["eps_prior_diag"]["tight1MeV"]["sigma_ratio"][0], R["eps_prior_diag"]["free30MeV"]["sigma_ratio"][0])
# figure
labs = firm + ub
M = np.array([E[k] for k in firm + ub])
fig, ax = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.6, 1]})
im = ax[0].imshow(np.log10(np.maximum(M, 1e-3)), aspect="auto", cmap="viridis", vmin=-2, vmax=1.2)
ax[0].set_xticks(range(12)); ax[0].set_xticklabels([n.replace("_g", "\n g") for n in NAMES], fontsize=8)
ax[0].set_yticks(range(len(labs))); ax[0].set_yticklabels(labs, fontsize=8)
for i in range(M.shape[0]):
    for j in range(12):
        ax[0].text(j, i, "%.2f" % M[i, j], ha="center", va="center", fontsize=6.5, color="w" if M[i, j] < 3 else "k")
ax[0].set_title("Entries: parameter shift / statistical error (joint fit, version 4, baseline kbase4)")
plt.colorbar(im, ax=ax[0], label="log10 entry")
x = np.arange(12)
ax[1].bar(x - 0.27, SIG / PRIOR, 0.27, label="statistical only")
ax[1].bar(x, tot(syst_firm) / PRIOR, 0.27, label="total, measured rows")
ax[1].bar(x + 0.27, tot(syst_all) / PRIOR, 0.27, label="total, incl. k2 and class bounds")
for y in (0.316, 0.949):
    ax[1].axhline(y, color="k", ls="--", lw=0.8)
ax[1].set_yscale("log"); ax[1].set_xticks(x); ax[1].set_xticklabels([n.replace("_g", "\n g") for n in NAMES], fontsize=8)
ax[1].set_ylabel("error / prior width"); ax[1].legend(fontsize=7); ax[1].set_title("Tiers (lines 0.316, 0.949)")
fig.tight_layout()
os.makedirs(os.path.dirname(FIG), exist_ok=True)
fig.savefig(FIG, dpi=130)
