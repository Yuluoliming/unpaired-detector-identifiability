import json
from pathlib import Path
d = json.loads(Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/kernel_pt_law_validation/results.json").read_text())
print("pooled:", {r: round(d["primary_test"]["pooled"][r]["canonical_ratio"],4) if False else round(d["secondary_test"]["pooled"][r]["canonical_ratio"],4) for r in ("jpsi","z")})
for region in ("jpsi","z"):
    rows = [r for r in d["primary_test"]["cells"] if r["region"]==region]
    lo = min(rows, key=lambda r: r["mean_pt"]); hi = max(rows, key=lambda r: r["mean_pt"])
    print(region, "cells:", len(rows), "lowest pT ratio", round(lo["ratio"],3), "at", round(lo["mean_pt"],1), "| highest pT ratio", round(hi["ratio"],3), "at", round(hi["mean_pt"],1))
    for key, fit in d["primary_test"]["trends"][region].items():
        print(f"  {region} {key}: slope {fit['slope_per_gev']*100:+.2f} %/GeV sig {fit['slope_significance']:.1f} chi2/dof {fit['chi2_per_dof']:.1f} n {fit['n_points']}")
