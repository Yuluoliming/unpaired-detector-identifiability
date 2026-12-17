import json
p = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S1_caliber_effect.json", encoding="utf-8"))
e = p["effect_val"]
print("removed_frac", e["removed_fraction_of_B"])
print("tails", json.dumps(e["tails"], indent=1))
print("dR_boundary", e["dR_boundary"])
print("global")
for comp, d in e["global"].items():
    print(" ", comp, "B f3=%.6f f5=%.6f med=%.6g s68=%.6g" % (d["B"]["f3"], d["B"]["f5"], d["B"]["med"], d["B"]["sigma68"]),
          "| Bp f3=%.6f f5=%.6f med=%.6g s68=%.6g" % (d["Bprime"]["f3"], d["Bprime"]["f5"], d["Bprime"]["med"], d["Bprime"]["sigma68"]),
          "| d_f3=%.6g d_f5=%.6g" % (d["delta_f3"], d["delta_f5"]))
# cell-level: where does removal concentrate?
cells = sorted(e["cells"], key=lambda c: -c["n_removed"])
print("top removed cells:", [(c["label"], c["N_B"], c["n_removed"], round(c["removed_fraction"],6)) for c in cells[:6]])
import statistics
fr = [c["removed_fraction"] for c in e["cells"]]
print("removed_fraction per cell min/median/max", min(fr), statistics.median(fr), max(fr))
f3r = [c["components"]["r_k"]["delta_f3"] for c in e["cells"]]
f5r = [c["components"]["r_k"]["delta_f5"] for c in e["cells"]]
print("delta_f3 r_k per cell min/median/max", min(f3r), statistics.median(f3r), max(f3r))
print("delta_f5 r_k per cell min/median/max", min(f5r), statistics.median(f5r), max(f5r))
print("n_rows_12353", p["n_rows_12353"])
print("n_rows_crossproc", json.dumps(p["n_rows_crossproc"], indent=1))
print("golden", p["golden"])
g = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/tests/otus_fastsim/golden/golden_values_Bprime_Aprime.json", encoding="utf-8"))
for cid in ("Aprime","Bprime"):
    r = g["r_k"][cid]
    print(cid, "train", r["all"]["N"], "med=%.10g s68=%.10g f3=%.8f f5=%.8f" % (r["all"]["med"], r["all"]["sigma68"], r["all"]["f3"], r["all"]["f5"]), "cells", len(r["cells"]), "outside N", r["outside"]["N"])

