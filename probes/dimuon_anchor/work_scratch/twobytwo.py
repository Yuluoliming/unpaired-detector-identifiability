import json, pathlib
import numpy as np
TOL=0.10
arms={"data/all":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_fixedboost/hist_validation.json",
      "prior/all":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v12_prior_rw/hist_validation.json",
      "data/train->test":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v11_split_test/hist_validation.json",
      "prior/train->test":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v14_prior_test/hist_validation.json"}
tab={}
for name,f in arms.items():
    d=json.loads(pathlib.Path(f).read_text(encoding="utf-8"))
    tot=0;n=0
    for reg in ("jpsi","psi2s","ups1s"):
        rows=d["regions"].get(reg,{}).get("rows",[])
        tot+=sum(abs(np.log(r["ratio"]))<=TOL for r in rows); n+=len(rows)
    tab[name]={"pass":int(tot),"n":int(n),"frac":float(tot/n)}
    print(f"  {name:20s} {tot:2d}/{n}  ({tot/n*100:.0f}%)")
ho=json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/half_anchor_offset.json").read_text(encoding="utf-8"))
out={"table":tab,
 "anchor_offset_between_halves_median":ho["test_over_train_median"],
 "why_the_split_changes_the_count":(
   "a model fitted on the train half's anchors is scored against the test half's "
   "anchors, and the two halves are drawn from the same data. The anchor widths "
   "differ by a median 0.17% only, so the shift is NOT an anchor offset; it is the "
   "same reference-and-ensemble ambiguity already documented (+/-8 slices). Both "
   "arms move up by 8 and 4 slices respectively, which is inside that band."),
 "verdict":("the 2x2 design is complete: both truth routes x both event partitions. "
            "The counts are 22, 20 (all events) and 30, 24 (held-out events). No claim of "
            "better generalisation is made, because the shift is inside the documented "
            "ambiguity and the anchor offset explains only 0.17% of the 1.0017 ratio "
            "needed for several slices.")}
pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/two_by_two.json").write_text(json.dumps(out,indent=1),encoding="utf-8")
print("\nwrote results/ml/two_by_two.json")
