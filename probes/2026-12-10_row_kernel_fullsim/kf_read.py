# -*- coding: utf-8 -*-
"""Reading of the row "kernel against the full simulation": stored outputs only (CPU).  Probe; simulation only.

Part A (kf_muon<TAG>.json): per eta bin and over all eta, for the J/psi muons' pT (8-30 GeV) and the Z muons'
(30-70 GeV): stretch, E-like shift, O-like shift, each with its bootstrap error; the same in units of the posterior
error of the data's main configuration (sb_run.json, main_n2.0: scale and K per eta bin, the common scale).
Part B (kf_run<TAG>.json, when present): world F against the 16 kernel worlds for scale and K per eta bin, the common
scale, the mean K of the inner and of the outer four eta bins, and the slope of O on the map.
The known answers and predictions of DESIGN.md are judged as written.

usage: [KF_SAMPLE=vt|all] python -B kf_read.py -> kf_read<TAG>.json, figures/2026-12-10_row_kernel_fullsim/kernel_against_full_simulation<TAG>.png
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kf_common as C  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
FIG = os.path.join(C.ROOT, "figures", "2026-12-10_row_kernel_fullsim")
load = lambda p: json.load(open(p, encoding="utf-8"))
ref = load(os.path.join(C.PROBES, "2026-12-10_solver_bookkeeping", "sb_run.json"))["runs"]["main_n2.0"]
SD_SCALE, SD_K, SD_COMMON = np.array(ref["sd"][0:8]), np.array(ref["sd"][16:24]), float(ref["sd"][40])
ETA = -2.1 + 0.6 * np.arange(8)
out = {"label": "probe; the kernel against the full simulation; simulation only; one session's check", "sample": C.SAMPLE,
       "data_posterior_errors": {"scale_per_eta_bin": SD_SCALE.tolist(), "K_per_eta_bin": SD_K.tolist(), "common_scale": SD_COMMON}, "tests": {}}
T = out["tests"]

# ------------------------------------------------------------------ part A
A = load(os.path.join(HERE, "kf_muon%s.json" % C.TAG))
S = A["summaries"]["full_simulation"]
pa = {}
for name in ("jpsi_8_30", "z_30_70"):
    rec = {}
    for key, unit in (("stretch", SD_K), ("E", SD_SCALE), ("O", None)):
        v = np.array([p[key] for p in S[name]["per_eta_bin"]])
        a = S[name]["all_eta"][key]
        rec[key] = {"per_eta_bin": v[:, 0].tolist(), "error": v[:, 1].tolist(), "z": (v[:, 0] / v[:, 1]).tolist(), "chi2_of_the_eight_against_zero": float(np.sum((v[:, 0] / v[:, 1]) ** 2)),
                    "all_eta": a, "all_eta_z": a[0] / a[1]}
        if unit is not None:
            rec[key]["per_eta_bin_in_data_posterior_errors"] = (v[:, 0] / unit).tolist()
            rec[key]["error_in_data_posterior_errors"] = (v[:, 1] / unit).tolist()
    rec["E"]["all_eta_in_posterior_errors_of_the_common_scale"] = [S[name]["all_eta"]["E"][0] / SD_COMMON, S[name]["all_eta"]["E"][1] / SD_COMMON]
    pa[name] = rec
tb = A["tables"]["full_simulation"]
lo, hi = np.array([tb[k]["tail_lo"][0] for k in tb]), np.array([tb[k]["tail_hi"][0] for k in tb])
within = (np.abs(lo - 1.0) < 0.2) & (np.abs(hi - 1.0) < 0.2)
pa["tails"] = {"bins": int(lo.size), "both_sides_within_20_percent": int(within.sum()), "share": float(within.mean()),
               "median_low_side": float(np.median(lo)), "median_high_side": float(np.median(hi))}
out["part_A"] = {"muons_used": A["muons_used"], "bins_used": A["bins_used"], "known_answers": A["tests"], "readings": pa}
z, j = pa["z_30_70"], pa["jpsi_8_30"]
T["PA1"] = {"largest_abs_stretch_Z": float(np.max(np.abs(z["stretch"]["per_eta_bin"]))), "hit": bool(np.max(np.abs(z["stretch"]["per_eta_bin"])) < 0.010)}
T["PA2"] = {"largest_abs_E_Z": float(np.max(np.abs(z["E"]["per_eta_bin"]))), "hit": bool(np.max(np.abs(z["E"]["per_eta_bin"])) < 5e-5)}
T["PA3"] = {"largest_abs_stretch_Jpsi": float(np.max(np.abs(j["stretch"]["per_eta_bin"]))), "hit": bool(np.max(np.abs(j["stretch"]["per_eta_bin"])) < 0.020)}
T["PA4"] = {"largest_abs_E_Jpsi": float(np.max(np.abs(j["E"]["per_eta_bin"]))), "hit": bool(np.max(np.abs(j["E"]["per_eta_bin"])) < 2e-4)}
T["PA5"] = {"O_all_eta_Z": z["O"]["all_eta"], "hit": bool(abs(z["O"]["all_eta"][0]) < 3e-5)}
T["PA6"] = {"share_of_bins_with_both_tails_within_20_percent": pa["tails"]["share"], "hit": bool(pa["tails"]["share"] >= 0.75)}
print("part A: %d muons, %d bins ; known answers %s" % (A["muons_used"], A["bins_used"], {k: v.get("pass") for k, v in A["tests"].items()}))
for name, lab in (("z_30_70", "Z muons 30-70 GeV"), ("jpsi_8_30", "J/psi muons 8-30 GeV")):
    r = pa[name]
    print(" %s" % lab)
    print("   stretch per eta bin   " + " ".join("%+.4f" % v for v in r["stretch"]["per_eta_bin"]) + "   errors " + " ".join("%.4f" % v for v in r["stretch"]["error"]))
    print("     in posterior errors " + " ".join("%+.2f" % v for v in r["stretch"]["per_eta_bin_in_data_posterior_errors"]) + "   ; chi2 of the eight %.1f ; all eta %+.4f +- %.4f"
          % (r["stretch"]["chi2_of_the_eight_against_zero"], r["stretch"]["all_eta"][0], r["stretch"]["all_eta"][1]))
    print("   E-like [1e-4]         " + " ".join("%+.2f" % (1e4 * v) for v in r["E"]["per_eta_bin"]) + "   errors " + " ".join("%.2f" % (1e4 * v) for v in r["E"]["error"]))
    print("     in posterior errors " + " ".join("%+.2f" % v for v in r["E"]["per_eta_bin_in_data_posterior_errors"]) + "   ; chi2 of the eight %.1f ; all eta %+.2e +- %.1e = %+.2f +- %.2f of the common scale's error"
          % (r["E"]["chi2_of_the_eight_against_zero"], r["E"]["all_eta"][0], r["E"]["all_eta"][1], *r["E"]["all_eta_in_posterior_errors_of_the_common_scale"]))
    print("   O-like [1e-4]         " + " ".join("%+.2f" % (1e4 * v) for v in r["O"]["per_eta_bin"]) + "   errors " + " ".join("%.2f" % (1e4 * v) for v in r["O"]["error"])
          + "   ; chi2 %.1f ; all eta %+.2e +- %.1e" % (r["O"]["chi2_of_the_eight_against_zero"], r["O"]["all_eta"][0], r["O"]["all_eta"][1]))

# ------------------------------------------------------------------ part B
pb = None
pB = os.path.join(HERE, "kf_run%s.json" % C.TAG)
if os.path.exists(pB) and "centre" in load(pB)["worlds"]:
    B = load(pB)
    Wd = B["worlds"]
    names = [k for k in Wd if k.startswith("K")]
    used = [k for k in names if Wd[k]["usable"]]
    est = lambda k: np.array(Wd[k]["est"])
    der = lambda e: np.concatenate([e[0:16], [e[0:8].mean(), e[10:14].mean(), np.concatenate([e[8:10], e[14:16]]).mean()]])   # 8 scale, 8 K, common scale, K inner, K outer
    labels = ["scale_eta%d" % i for i in range(8)] + ["K_eta%d" % i for i in range(8)] + ["common_scale", "K_inner_four", "K_outer_four"]
    K = np.array([der(est(k)) for k in used])
    mean, sd = K.mean(axis=0), K.std(axis=0, ddof=1)
    f, cen = der(est("F")), der(est("centre"))
    shift = f - mean
    zz = shift / sd
    unit = np.concatenate([SD_SCALE, SD_K, [SD_COMMON, np.sqrt(np.sum(SD_K[2:6] ** 2)) / 4.0, np.sqrt(np.sum(SD_K[[0, 1, 6, 7]] ** 2)) / 4.0]])
    pb = {"kernel_worlds": len(names), "kernel_worlds_used": len(used), "world_F_usable": bool(Wd["F"]["usable"]), "labels": labels,
          "world_F": f.tolist(), "null_mean": mean.tolist(), "null_sd": sd.tolist(), "shift": shift.tolist(), "z": zz.tolist(),
          "shift_in_data_posterior_errors": (shift / unit).tolist(), "null_sd_in_data_posterior_errors": (sd / unit).tolist(),
          "unit_note": "inner and outer K: the data's errors of the four bins combined as if independent",
          "rows": {k: [Wd[k]["phi_rows"], Wd[k]["groups"], Wd[k]["group_rows_used"]] for k in ["F"] + names[:3]}, "chi2_F": Wd["F"]["chi2"], "chi2_null_mean": np.mean([Wd[k]["chi2"] for k in used], axis=0).tolist(),
          "chi2_null_sd": np.std([Wd[k]["chi2"] for k in used], axis=0, ddof=1).tolist(),
          "slope_of_O_on_the_map": {"F": Wd["F"]["slope_of_O_on_the_map"], "kernel_worlds": [Wd[k]["slope_of_O_on_the_map"] for k in used], "centre": Wd["centre"]["slope_of_O_on_the_map"]},
          "largest_end_point_step": {k: (max(Wd[k]["full_step_at_the_end_points"]) if Wd[k]["full_step_at_the_end_points"] else None) for k in Wd}}
    out["part_B"] = pb
    se = sd / np.sqrt(len(used))
    ok5 = np.abs(mean[:16] - cen[:16]) < 3.5 * se[:16]
    T["KB3"] = B["tests"]["KB3"]
    T["KB5"] = {"readings_within_3.5_standard_errors": int(ok5.sum()), "of": 16, "differences_in_standard_errors": ((mean[:16] - cen[:16]) / se[:16]).tolist(), "pass": bool(ok5.sum() >= 15)}
    T["KB6"] = {"solves_not_usable": [k for k in Wd if not Wd[k]["usable"]], "pass": bool(all(Wd[k]["usable"] for k in Wd))}
    ratio = sd[:8] / np.mean([np.array(Wd[k]["sd"][0:8]) for k in used], axis=0)
    T["PB2"] = {"spread_over_reported_posterior_error_scale": ratio.tolist(), "hit": bool(np.all((ratio > 0.3) & (ratio < 0.9)))}
    T["PB3"] = {"largest_abs_z": float(np.max(np.abs(zz[:16]))), "hit": bool(np.max(np.abs(zz[:16])) <= 3.0)}
    T["PB4"] = {"K_inner_four_shift": float(shift[17]), "z": float(zz[17]), "hit": bool(shift[17] < 0.0)}
    T["PB5"] = {"common_scale_shift": float(shift[16]), "z": float(zz[16]), "hit": bool(abs(shift[16]) < 1e-4)}
    sl = np.array(pb["slope_of_O_on_the_map"]["kernel_worlds"])
    lo_, hi_ = sl.min() - 0.2 * (sl.max() - sl.min()), sl.max() + 0.2 * (sl.max() - sl.min())
    T["PB6"] = {"slope_F": pb["slope_of_O_on_the_map"]["F"], "range_of_the_kernel_worlds_widened": [float(lo_), float(hi_)], "hit": bool(lo_ <= pb["slope_of_O_on_the_map"]["F"] <= hi_)}
    a_st = np.array(z["stretch"]["per_eta_bin"])
    a_z = np.array(z["stretch"]["z"])
    corr = float(np.corrcoef(shift[8:16], a_st)[0, 1])
    both_zero = bool(np.all(np.abs(zz[8:16]) < 2.0) and np.all(np.abs(a_z) < 2.0))
    T["PB7"] = {"correlation_of_the_K_shift_with_the_stretch_of_part_A": corr, "both_compatible_with_zero": both_zero, "hit": bool(corr > 0.5 or both_zero)}
    print("part B: world F against %d kernel worlds (%d usable) ; rows F %s ; chi2 F %s, null %s +- %s" % (len(names), len(used), pb["rows"]["F"], " ".join("%.1f" % v for v in pb["chi2_F"]),
          " ".join("%.1f" % v for v in pb["chi2_null_mean"]), " ".join("%.1f" % v for v in pb["chi2_null_sd"])))
    for a, b, lab, sc in ((0, 8, "scale [1e-4]", 1e4), (8, 16, "K", 1.0)):
        print("   %-13s F - null " % lab + " ".join(("%+.2f" if sc > 1 else "%+.4f") % (sc * v) for v in shift[a:b]) + "   spread " + " ".join(("%.2f" if sc > 1 else "%.4f") % (sc * v) for v in sd[a:b]))
        print("     z            " + " ".join("%+.2f" % v for v in zz[a:b]) + "   ; in data posterior errors " + " ".join("%+.2f" % v for v in (shift / unit)[a:b]))
    print("   common scale: shift %+.2e, spread %.1e, z %+.2f, %+.2f data posterior errors ; K inner four %+.4f (z %+.2f), outer four %+.4f (z %+.2f)"
          % (shift[16], sd[16], zz[16], shift[16] / unit[16], shift[17], zz[17], shift[18], zz[18]))
    print("   slope of O on the map: F %.3f ; kernel worlds %.3f to %.3f (mean %.3f) ; noise-free centre %.3f" % (pb["slope_of_O_on_the_map"]["F"], sl.min(), sl.max(), sl.mean(), pb["slope_of_O_on_the_map"]["centre"]))
print("tests: " + json.dumps(T))
json.dump(out, open(os.path.join(HERE, "kf_read%s.json" % C.TAG), "w", encoding="utf-8"), indent=1)

# ------------------------------------------------------------------ figure
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, BLUE, ORANGE, GREY = "#222222", "#0072B2", "#D55E00", "#888888"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555555", "axes.labelcolor": INK,
                     "xtick.color": "#555555", "ytick.color": "#555555"})
ncol = 4 if pb else 2
fig, axs = plt.subplots(1, ncol, figsize=(5.4 * ncol, 4.8))
for ax, key, sc, yl, unit in ((axs[0], "stretch", 1.0, "sigma_68(full simulation) / sigma_68(kernel) - 1", SD_K), (axs[1], "E", 1e4, "median shift, charge average [1e-4]", SD_SCALE)):
    ax.fill_between(ETA, -sc * unit, sc * unit, color="#E3E3E3", lw=0, step=None, label="posterior error of the data's solve")
    for name, col, mk, dx, lab in (("z_30_70", BLUE, "o", -0.06, "Z muons, 30-70 GeV"), ("jpsi_8_30", ORANGE, "s", 0.06, "J/psi muons, 8-30 GeV")):
        r = pa[name][key]
        ax.errorbar(ETA + dx, sc * np.array(r["per_eta_bin"]), yerr=sc * np.array(r["error"]), fmt=mk, color=col, ms=6, mec="white", mew=1.0, lw=1.3, capsize=2.5, label=lab)
    ax.axhline(0.0, color="#555555", lw=0.8)
    ax.set_xlabel("generated eta (bins of 0.6)")
    ax.set_ylabel(yl)
    ax.grid(axis="y", color="#E6E6E6", lw=0.8)
axs[0].legend(loc="upper left", frameon=False, fontsize=8.5)
axs[0].set_title("(a) per muon: width", fontsize=10.5, loc="left")
axs[1].set_title("(b) per muon: shift", fontsize=10.5, loc="left")
if pb:
    for ax, a, b, sc, yl, ttl in ((axs[2], 8, 16, 1.0, "K: world F minus the kernel worlds' mean", "(c) rows, Z only: K"),
                                  (axs[3], 0, 8, 1e4, "scale: world F minus the kernel worlds' mean [1e-4]", "(d) rows, Z only: scale")):
        ax.fill_between(ETA, -sc * sd[a:b], sc * sd[a:b], color="#CFE3F1", lw=0, label="spread of the %d kernel worlds" % len(used))
        ax.plot(ETA, sc * shift[a:b], "o-", color=BLUE, ms=6.5, mec="white", mew=1.0, lw=1.4, label="world F (full simulation)")
        if a == 8:
            r = pa["z_30_70"]["stretch"]
            ax.errorbar(ETA + 0.08, np.array(r["per_eta_bin"]), yerr=np.array(r["error"]), fmt="D", color=GREY, ms=4.5, mec="white", mew=0.8, lw=1.0, capsize=2, label="per muon (panel a, Z muons)")
        ax.axhline(0.0, color="#555555", lw=0.8)
        ax.set_xlabel("eta (bins of 0.6)")
        ax.set_ylabel(yl)
        ax.grid(axis="y", color="#E6E6E6", lw=0.8)
        ax.legend(loc="best", frameon=False, fontsize=8.5)
        ax.set_title(ttl, fontsize=10.5, loc="left")
fig.suptitle("Simulation only (probe): the kernel against the full simulation it was learned from; held-out muons%s" % ("" if C.SAMPLE == "vt" else " AND the training split"),
             fontsize=11, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.94))
os.makedirs(FIG, exist_ok=True)
fig.savefig(os.path.join(FIG, "kernel_against_full_simulation%s.png" % C.TAG), dpi=130)
print("figure written")
