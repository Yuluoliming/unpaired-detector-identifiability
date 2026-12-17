import json, pathlib
import numpy as np
new = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_fixedboost/hist_validation.json").read_text(encoding="utf-8"))
split = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/split_difference.json").read_text(encoding="utf-8"))
TOL = 0.10
sig = split["median_abs_split_diff_pct"]/100.0     # the reference fluctuation
rows=[]
for reg, blk in new.get("regions",{}).items():
    for r in blk.get("rows",[]):
        lr = abs(np.log(r["ratio"]))
        rows.append((reg, lr))
rows.sort(key=lambda x: x[1])
n = len(rows)
passes = sum(1 for _,lr in rows if lr <= TOL)
# how many sit within one reference-fluctuation of the boundary
edge = sum(1 for _,lr in rows if abs(lr - TOL) <= sig)
print(f"  pass count at the fixed 10% band : {passes}/{n}")
print(f"  slices within one reference-fluctuation ({sig*100:.2f}%) of the band edge: {edge}/{n}")
print(f"  -> the pass count carries an ambiguity of about +/-{edge} slices")
print(f"  ratios sorted (log|x|): " + ", ".join(f"{lr:.3f}" for _,lr in rows[:8]) + " ...")
# what band width would be stable against the reference fluctuation? 
print(f"\n  a band that is stable against the reference fluctuation needs >= "
      f"{sig*100:.1f}% ... and >= 2 sigma of the per-slice anchor error, which for")
print(f"  Upsilon is 3.70%, so a 10% band is only 2.7x the anchor's own statistical error")
out = {
 "pass_count": passes, "n_slices": n,
 "band": TOL,
 "reference_fluctuation_median_pct": sig*100,
 "slices_near_the_edge": edge,
 "ambiguity_on_the_pass_count": f"+/-{edge} slices",
 "statement": (f"the pass count is {passes}/{n} at a fixed 10% band, but {edge} slices sit "
   f"within one reference-fluctuation ({sig*100:.2f}%) of that boundary. The pass count is "
   f"therefore not a well-determined statistic: re-deriving the reference on a different "
   f"event half can move it by about {edge}."),
 "review_item": "this is the quantitative answer to item 6: the 10% band is an acceptance "
   "threshold, and the reference itself fluctuates by a median 2% between event halves"
}
pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/band_stability.json").write_text(json.dumps(out,indent=1),encoding="utf-8")
print("\nwrote results/ml/band_stability.json")
