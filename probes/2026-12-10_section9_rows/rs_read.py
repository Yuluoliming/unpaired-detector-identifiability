# -*- coding: utf-8 -*-
"""Reading of the rows "J/psi spectrum weight" and "event selection (exactly two muons)" on the field configuration:
stored outputs only (CPU).  Probe; data readings are not results.

Inputs  rs_run.json (rs_solve.py: runs main, swnorm, swindex, swcurv, swindexminus, evg2, evz, evj)
        ../2026-12-09_global_track_rule/gt_rs_fit.json (gt_post_fit.py: held-out fits on the stored histograms for the
            fields main_n2p0, swindex, swcurv, swnorm, evg2)
        ../2026-12-10_row_event_selection/ev_fit_b.json (the histograms of the neighbour selection, templates of evg2)
The known answers and predictions of the two DESIGN.md files are judged as written there.
Units: a "move" is (variant - main) / (posterior error of main), for the 48 functionals of the solver
(0-7 scale, 8-15 phi-average of O, 16-23 K, 24-31 L, 32-39 common d and its differences, 40 common scale, 41-47) and
for the 216 readings of section 8.5.

usage: python -B rs_read.py -> rs_read.json, figures/2026-12-10_section9_rows/two_rows.png
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
ROOT = os.path.dirname(PROBES)
FIG = os.path.join(ROOT, "figures", "2026-12-10_section9_rows")
load = lambda *p: json.load(open(os.path.join(*p), encoding="utf-8"))
R = load(HERE, "rs_run.json")
RUN = R["runs"]
main = RUN["main"]
E, SD = (lambda s: np.array(s["est"])), (lambda s: np.array(s["sd"]))
E2, SD2 = (lambda s: np.array(s["est216"])), (lambda s: np.array(s["sd216"]))
move = lambda v: (E(RUN[v]) - E(main)) / SD(main)
move2 = lambda v: (E2(RUN[v]) - E2(main)) / SD2(main)
SKL = np.r_[0:8, 16:24, 24:32]                                   # scale, K, L among the 48
NAMES = {0: "scale", 8: "phi-average of O", 16: "K", 24: "L", 32: "common d and differences", 40: "common scale and the rest"}
out = {"label": "probe; two rows of section 9 on the field configuration; data readings are not results", "tests": {}, "solver": {}}
T = out["tests"]
T["KR1"] = R["tests"].get("KR1")
for v, s in RUN.items():
    e = s["solver"]["end_point"]
    out["solver"][v] = {"full_step_at_the_end_point": e["full_step_in_posterior_errors"], "usable": bool(e["usable_as_a_reading"]),
                        "iterations": [len(s["pass_1"]["solver"]["iterations"]), len(s["solver"]["iterations"])],
                        "five_trials_failed": [s["pass_1"]["solver"]["iterations_with_all_five_trials_failed"], s["solver"]["iterations_with_all_five_trials_failed"]]}
print("KR1: %s" % json.dumps(T["KR1"]))
print("solver: " + json.dumps(out["solver"]))


def heldout(fit, key, conf, cset):
    c = fit["configurations"][conf]["combined"][cset]
    i = fit["other_keys_in_the_order_of_the_lists"].index(key)
    return c["draws_delta1e4"][i] - c["central_delta1e4"]["mean"], c["draws_s"][i] - c["central_s"]["mean"]


HO = None
p_ho = os.path.join(PROBES, "2026-12-09_global_track_rule", "gt_rs_fit.json")
if os.path.exists(p_ho):
    HO = load(p_ho)
    T["KW6_KF1"] = HO["tests"].get("KF1")
    print("KW6 (KF1 of gt_post_fit): %s" % json.dumps(T["KW6_KF1"]))
UPS, PSI = "Ups|glob, SS all|weighted, reference N", "psi2S|rule, SS all"

# ------------------------------------------------------------------ row A: the J/psi spectrum weight
if all(k in RUN for k in ("swnorm", "swindex", "swcurv")):
    dirs = ("norm", "index", "curv")
    mv = {d: move("sw" + d) for d in dirs}
    mv2 = {d: move2("sw" + d) for d in dirs}
    quad, quad2 = np.sqrt(sum(mv[d] ** 2 for d in dirs)), np.sqrt(sum(mv2[d] ** 2 for d in dirs))
    A = {"largest_move_per_direction_first_40": {d: float(np.max(np.abs(mv[d][:40]))) for d in dirs},
         "largest_move_per_direction_scale_K_L": {d: float(np.max(np.abs(mv[d][SKL]))) for d in dirs},
         "largest_move_per_direction_216": {d: float(np.max(np.abs(mv2[d]))) for d in dirs},
         "quadrature_largest_first_40": float(np.max(quad[:40])), "quadrature_largest_scale_K_L": float(np.max(quad[SKL])), "index_of_the_largest_scale_K_L": int(SKL[np.argmax(quad[SKL])]),
         "quadrature_largest_216": float(np.max(quad2)), "quadrature_scale": quad[0:8].tolist(), "quadrature_K": quad[16:24].tolist(), "quadrature_L": quad[24:32].tolist(),
         "quadrature_common_scale": float(quad[40]), "times_1.99": {"scale_K_L": float(1.99 * np.max(quad[SKL])), "216": float(1.99 * np.max(quad2))},
         "moves": {d: mv[d].tolist() for d in dirs}}
    big = max(dirs, key=lambda d: A["largest_move_per_direction_first_40"][d])
    T["PS1"] = {"largest": A["largest_move_per_direction_first_40"], "hit": bool(max(A["largest_move_per_direction_first_40"].values()) < 0.15)}
    T["PS2"] = {"direction_with_the_largest_move": big, "hit": bool(big == "index")}
    T["PS3"] = {"largest_quadrature": A["quadrature_largest_first_40"], "hit": bool(A["quadrature_largest_first_40"] < 0.20)}
    T["PS6"] = {"largest_move_norm": A["largest_move_per_direction_first_40"]["norm"], "hit": bool(A["largest_move_per_direction_first_40"]["norm"] < 0.03)}
    if "swindexminus" in RUN:
        a, b = mv["index"][:40], move("swindexminus")[:40]
        sel = (np.abs(a) > 0.02) | (np.abs(b) > 0.02)
        bad = np.abs(a + b)[sel] > 0.2 * np.maximum(np.abs(a), np.abs(b))[sel]
        A["index_minus"] = {"readings_moving_by_more_than_0.02": int(sel.sum()), "not_antisymmetric_within_20_percent": int(bad.sum()),
                            "largest_sum_over_larger": (float(np.max(np.abs(a + b)[sel] / np.maximum(np.abs(a), np.abs(b))[sel])) if sel.any() else None)}
        T["PS4"] = dict(A["index_minus"], hit=bool(not bad.any()))
    if HO is not None:
        ho = {d: {"Ups_all": heldout(HO, "sw" + d, UPS, "all"), "psi2S_six": heldout(HO, "sw" + d, PSI, "six"), "psi2S_all": heldout(HO, "sw" + d, PSI, "all")} for d in dirs}
        q = lambda k, i: float(np.sqrt(sum(ho[d][k][i] ** 2 for d in dirs)))
        A["heldout_moves"] = ho
        A["heldout_quadrature"] = {k: {"delta1e4": q(k, 0), "s": q(k, 1)} for k in ("Ups_all", "psi2S_six", "psi2S_all")}
        T["PS5"] = {"moves": ho, "hit": bool(all(abs(ho[d]["Ups_all"][0]) < 0.03 and abs(ho[d]["Ups_all"][1]) < 0.0005 and abs(ho[d]["psi2S_six"][0]) < 0.05 and abs(ho[d]["psi2S_six"][1]) < 0.001 for d in dirs))}
    out["row_A_spectrum_weight"] = A
    print("row A: largest move per direction, first 40: %s ; scale/K/L: %s ; all 216: %s" % tuple(json.dumps({k: round(v, 4) for k, v in A[n].items()}) for n in
          ("largest_move_per_direction_first_40", "largest_move_per_direction_scale_K_L", "largest_move_per_direction_216")))
    print("   quadrature: scale/K/L %.4f (functional %d), first 40 %.4f, 216 readings %.4f, common scale %.4f ; times 1.99: %.4f"
          % (A["quadrature_largest_scale_K_L"], A["index_of_the_largest_scale_K_L"], A["quadrature_largest_first_40"], A["quadrature_largest_216"], A["quadrature_common_scale"], A["times_1.99"]["scale_K_L"]))
    if HO is not None:
        print("   held-out, quadrature of the three directions: " + json.dumps(A["heldout_quadrature"]))

# ------------------------------------------------------------------ row C: the event selection
if "evg2" in RUN:
    C = {}
    for v in ("evg2", "evz", "evj"):
        if v not in RUN:
            continue
        m, sg, sm = move(v), SD(RUN[v]), SD(main)
        use = sg < 0.98 * sm
        z = np.where(use, (E(RUN[v]) - E(main)) / np.sqrt(np.maximum(sm ** 2 - sg ** 2, 1e-300)), np.nan)
        m2 = move2(v)
        C[v] = {"moves": m.tolist(), "posterior_error_ratio": (sg / sm).tolist(), "hausman_z": [None if np.isnan(x) else float(x) for x in z],
                "largest_move_scale": float(np.max(np.abs(m[0:8]))), "largest_move_K": float(np.max(np.abs(m[16:24]))), "largest_move_K_inner_four": float(np.max(np.abs(m[18:22]))),
                "largest_move_L": float(np.max(np.abs(m[24:32]))), "move_common_scale": float(m[40]), "largest_move_216": float(np.max(np.abs(m2))),
                "index_of_the_largest_move_216": int(np.argmax(np.abs(m2))),
                "largest_abs_hausman_z_scale_K_L": (float(np.nanmax(np.abs(z[SKL]))) if np.any(use[SKL]) else None), "readings_with_a_hausman_z_scale_K_L": int(use[SKL].sum()),
                "chi2": RUN[v]["chi2"], "rows": RUN[v]["rows"], "K_inner_four": [float(np.mean(E(main)[18:22])), float(np.mean(E(RUN[v])[18:22]))],
                "common_scale": [float(E(main)[40]), float(E(RUN[v])[40])], "L_mean_MeV": [float(1e3 * np.mean(E(main)[24:32])), float(1e3 * np.mean(E(RUN[v])[24:32]))]}
        print("row C, %s: largest move scale %.2f, K %.2f (inner four %.2f), L %.2f, common scale %+.2f ; all 216: %.2f ; Hausman |z| scale/K/L up to %s (%d readings)"
              % (v, C[v]["largest_move_scale"], C[v]["largest_move_K"], C[v]["largest_move_K_inner_four"], C[v]["largest_move_L"], C[v]["move_common_scale"], C[v]["largest_move_216"],
                 "-" if C[v]["largest_abs_hausman_z_scale_K_L"] is None else "%.2f" % C[v]["largest_abs_hausman_z_scale_K_L"], C[v]["readings_with_a_hausman_z_scale_K_L"]))
        print("      moves: scale %s | K %s | L %s" % (" ".join("%+.2f" % x for x in m[0:8]), " ".join("%+.2f" % x for x in m[16:24]), " ".join("%+.2f" % x for x in m[24:32])))
        print("      K inner four %.4f -> %.4f ; common scale %.4fe-3 -> %.4fe-3 ; L mean %.2f -> %.2f MeV ; chi2 Z %s | J/psi %s"
              % (*C[v]["K_inner_four"], 1e3 * C[v]["common_scale"][0], 1e3 * C[v]["common_scale"][1], *C[v]["L_mean_MeV"],
                 " ".join("%.1f" % x for x in RUN[v]["chi2"][0]), " ".join("%.1f" % x for x in RUN[v]["chi2"][1])))
    g = C["evg2"]
    T["PE3"] = {"largest_move_scale": g["largest_move_scale"], "largest_move_K_inner_four": g["largest_move_K_inner_four"],
                "hit": bool(g["largest_move_scale"] < 0.5 and g["largest_move_K_inner_four"] < 1.0)}
    T["PE4"] = {"largest_abs_z": g["largest_abs_hausman_z_scale_K_L"], "readings": g["readings_with_a_hausman_z_scale_K_L"],
                "hit": (None if g["largest_abs_hausman_z_scale_K_L"] is None else bool(g["largest_abs_hausman_z_scale_K_L"] < 3.0))}
    p_b = os.path.join(PROBES, "2026-12-10_row_event_selection", "ev_fit_b.json")
    if os.path.exists(p_b):
        FB = load(p_b)
        MC = FB["main_configurations"]
        T["KE7"] = FB["tests"]["KE7"]
        tab = {}
        for reg in ("Jpsi", "psi2S", "Ups", "Z"):
            tab[reg] = {k: {"delta1e4": [MC[k][reg]["combined_delta1e4"]["mean"], MC[k][reg]["combined_delta1e4"]["err"]], "s": [MC[k][reg]["combined_s"]["mean"], MC[k][reg]["combined_s"]["err"]],
                            "fixed_chi2": [MC[k][reg]["sum_fixed_chi2"], MC[k][reg]["sum_fixed_ndf"]], "excluded_cells": MC[k][reg]["excluded_cells"]} for k in "abcd"}
            print("   %-6s " % reg + " | ".join("%s: delta %+.3f+-%.3f s %.4f+-%.4f chi2 %.0f/%d" % (k, *tab[reg][k]["delta1e4"], *tab[reg][k]["s"], *tab[reg][k]["fixed_chi2"]) for k in "abcd"))
        C["heldout"] = tab
        dm = lambda reg, q: tab[reg]["b"][q][0] - tab[reg]["a"][q][0]
        T["PE5"] = {"Ups": [dm("Ups", "delta1e4"), dm("Ups", "s")], "psi2S": [dm("psi2S", "delta1e4"), dm("psi2S", "s")],
                    "hit": bool(abs(dm("Ups", "delta1e4")) < 0.15 and abs(dm("Ups", "s")) < 0.006 and abs(dm("psi2S", "delta1e4")) < 0.30 and abs(dm("psi2S", "s")) < 0.012)}
        T["PE6"] = {"Ups_delta1e4_case_b": tab["Ups"]["b"]["delta1e4"], "hit": bool(0.9 <= tab["Ups"]["b"]["delta1e4"][0] <= 1.5)}
    out["row_C_event_selection"] = C
print("tests: " + json.dumps(T))
json.dump(out, open(os.path.join(HERE, "rs_read.json"), "w", encoding="utf-8"), indent=1, default=float)

# ------------------------------------------------------------------ figure
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK = "#222222"
COL = {"norm": "#56B4E9", "index": "#0072B2", "curv": "#009E73", "evg2": "#D55E00", "evz": "#E69F00", "evj": "#CC79A7"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555555", "axes.labelcolor": INK,
                     "xtick.color": "#555555", "ytick.color": "#555555"})
eta = -2.1 + 0.6 * np.arange(8)
fig, axs = plt.subplots(2, 3, figsize=(16.5, 8.6))
for col, (a, lab) in enumerate(((0, "scale"), (16, "K"), (24, "L"))):
    ax = axs[0, col]
    if "row_A_spectrum_weight" in out:
        for d, mk in (("norm", "v"), ("index", "o"), ("curv", "s")):
            ax.plot(eta, move("sw" + d)[a:a + 8], mk + "-", color=COL[d], ms=6, mec="white", mew=1.0, lw=1.3, label="spectrum %s + 1 sigma" % ("level" if d == "norm" else "index" if d == "index" else "curvature"))
        if "swindexminus" in RUN:
            ax.plot(eta, move("swindexminus")[a:a + 8], "o--", color=COL["index"], ms=5, mfc="white", lw=1.0, label="spectrum index - 1 sigma")
    ax.axhline(0.0, color="#555555", lw=0.8)
    ax.set_ylabel("move of %s [posterior errors of the main solve]" % lab)
    ax.set_xlabel("eta bin (width 0.6)")
    ax.grid(axis="y", color="#E6E6E6", lw=0.8)
    ax.set_title("(%s) J/psi spectrum weight: %s" % ("abc"[col], lab), fontsize=10.5, loc="left")
    if col == 0:
        ax.legend(loc="best", frameon=False, fontsize=8.5)
    ax = axs[1, col]
    for v, mk, lb in (("evg2", "o", "both resonances: any further muons allowed"), ("evz", "s", "Z rows only"), ("evj", "^", "J/psi rows only")):
        if v in RUN:
            ax.plot(eta, move(v)[a:a + 8], mk + "-", color=COL[v], ms=6, mec="white", mew=1.0, lw=1.3, label=lb)
    ax.axhline(0.0, color="#555555", lw=0.8)
    ax.axhspan(-1.0, 1.0, color="#EEEEEE", lw=0, zorder=0)
    ax.set_ylabel("move of %s [posterior errors of the main solve]" % lab)
    ax.set_xlabel("eta bin (width 0.6)")
    ax.grid(axis="y", color="#E6E6E6", lw=0.8)
    ax.set_title("(%s) event selection: %s" % ("def"[col], lab), fontsize=10.5, loc="left")
    if col == 0:
        ax.legend(loc="best", frameon=False, fontsize=8.5)
fig.suptitle("Data, exploratory (probe): two rows of the systematic table on the field configuration. Top: the J/psi spectrum weight moved by one sigma. "
             "Bottom: 'exactly two good muons' in place of 'exactly two muons'", fontsize=10.5, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.95))
os.makedirs(FIG, exist_ok=True)
fig.savefig(os.path.join(FIG, "two_rows.png"), dpi=130)
print("figure written")
