import json, pathlib
import numpy as np
# corrected per-region medians and pass counts
new = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_fixedboost/hist_validation.json").read_text(encoding="utf-8"))
split = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/corrected_split.json").read_text(encoding="utf-8"))
TOL=0.10
meds=[]
for reg, blk in new.get("regions",{}).items():
    rows=blk.get("rows",[])
    if rows: meds += [r["ratio"] for r in rows]
lo, hi = min(meds), max(meds)
bp = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/systematics/budget.json")
b = json.loads(bp.read_text(encoding="utf-8"))
n_fixed = 0
for row in b["rows"]:
    if row["source"].startswith("per-slice mass closure scatter"):
        row["value"] = (f"{split['total']['pass']}/{split['total']['n']} slices within 10% "
                        f"(out-of-sample {split['out_of_sample']['pass']}/"
                        f"{split['out_of_sample']['n']})")
        row["size"] = (f"10% (tolerance), median ratios {lo:.3f}-{hi:.3f}; recomputed after the "
                       f"inverse-boost fix")
        n_fixed += 1
bp.write_text(json.dumps(b, indent=1), encoding="utf-8")
print(f"budget.json: updated {n_fixed} row -> {split['total']['pass']}/{split['total']['n']}, "
      f"ratios {lo:.3f}-{hi:.3f}")
