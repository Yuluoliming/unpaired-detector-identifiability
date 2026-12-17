# -*- coding: utf-8 -*-
"""Figure of the Upsilon-offset probe: the offset and each test's change (probe; one implementation; sandbox numbers)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(os.path.dirname(os.path.dirname(HERE)), "figures", "2026-12-08_upsilon_offset")
os.makedirs(FIG, exist_ok=True)
R = json.load(open(os.path.join(HERE, "uo_fit_results.json"), encoding="utf-8"))
Q = json.load(open(os.path.join(HERE, "uo_u4u5_results.json"), encoding="utf-8"))
U1 = json.load(open(os.path.join(HERE, "uo_u1.json"), encoding="utf-8"))
S6 = json.load(open(os.path.join(HERE, "uo_u6_results.json"), encoding="utf-8"))

base = R["baseline"]["combined_delta1e4"]
rows = []   # (label, value, error, kind)
rows.append(("Stored offset (Ups, model N)", base["mean"], base["err"], "offset"))
e1 = U1["expected_contribution_to_delta_Upsilon_1e4"]
rows.append(("U1 expected contribution (PDG - template masses)", e1["value"], e1["error_from_pdg"], "contrib"))
for n in ("1.5", "2.0", "2.5"):
    c = R["U2"]["n"][n]["combined"]
    rows.append(("U2 window mean, n=%s sigma68 (reading)" % n, c["mean"], c["err"], "reading"))
for k, v in R["U3"].items():
    if k.startswith("U3f0"):
        continue
    rows.append((k.replace(" (OS, SS)", "") + " (change)", v["change_in_delta"], v["approx_error_of_change"], "change"))
d = Q["U4"]["derivatives"]
rows.append(("U4 net radiation, 20% (1S only; J/psi-anchored)", d["net_for_0.2_1S_only"], 0.2 * np.hypot(0.43, 0.93 * 0.43), "change"))
for k, v in Q["U5"]["fits"].items():
    rows.append(("U5 " + k + " (change)", v["change_in_delta"], np.sqrt(abs(v["combined_delta1e4"]["err"] ** 2 - base["err"] ** 2)), "change"))

col = {"offset": "#222222", "contrib": "#1b7f5c", "reading": "#b34a00", "change": "#2b5fa8"}
fig, ax = plt.subplots(1, 2, figsize=(15, 8.5), gridspec_kw={"width_ratios": [1.35, 1]})
a = ax[0]
y = np.arange(len(rows))[::-1]
for yy, (lab, v, e, kind) in zip(y, rows):
    a.errorbar(v, yy, xerr=e, fmt="o", color=col[kind], capsize=3)
a.set_yticks(y)
a.set_yticklabels([r[0] for r in rows], fontsize=8.5)
a.axvline(0, color="gray", lw=0.8)
a.axvline(base["mean"], color="#222222", lw=0.8, ls="--")
a.axvspan(base["mean"] - base["err"], base["mean"] + base["err"], color="#222222", alpha=0.07)
a.set_xlabel("delta of the Upsilon template peak (units of 1e-4)  /  change of delta")
a.set_title("A. The offset and what each test does to it\n(error bars on U3 and U5 changes are approximate: sqrt|e_variant^2 - e_base^2|)", fontsize=9.5)
a.grid(axis="x", alpha=0.25)
# panel B: U6
b = ax[1]
yy, ticks, labs = 0, [], []
for res, name in (("Upsilon", "Upsilon(1S) fit"), ("Jpsi", "J/psi fit")):
    for sp, spn in (("dphi", "|dphi| tercile"), ("sign", "sign of D"), ("softpt", "softer mu pT")):
        for c in S6[res]["splits"][sp]["classes"]:
            dd = c["combined_delta1e4"]
            b.errorbar(dd["mean"], -yy, xerr=dd["err"], fmt="o", color="#2b5fa8" if res == "Upsilon" else "#b34a00", capsize=3)
            ticks.append(-yy)
            labs.append("%s: %s, %s" % (name.split()[0], spn, c["label"]))
            yy += 1
        yy += 0.5
b.set_yticks(ticks)
b.set_yticklabels(labs, fontsize=8)
b.axvline(base["mean"], color="#2b5fa8", lw=0.8, ls="--")
b.axvline(R["baseline"]["combined_delta1e4"]["mean"] * 0 + S6["Jpsi"]["splits"]["all"]["classes"][0]["combined_delta1e4"]["mean"], color="#b34a00", lw=0.8, ls="--")
b.set_xlabel("delta in the subset (units of 1e-4); dashed: unsplit Upsilon (blue), J/psi (orange)")
b.set_title("B. U6: delta in subsets (each class fitted on its own)", fontsize=9.5)
b.grid(axis="x", alpha=0.25)
fig.text(0.01, 0.005, "probe; one implementation; sandbox numbers (not results). Positive delta: data peak above the prediction.", fontsize=8)
fig.tight_layout(rect=(0, 0.02, 1, 1))
fig.savefig(os.path.join(FIG, "offset_budget.png"), dpi=140)
print("saved", os.path.join(FIG, "offset_budget.png"))
