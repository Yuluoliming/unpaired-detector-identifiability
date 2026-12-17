import json, pathlib
import numpy as np
full=json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json").read_text(encoding="utf-8"))
tr=json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary_train.json").read_text(encoding="utf-8"))
te=json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary_test.json").read_text(encoding="utf-8"))
def idx(d):
    o={}
    for reg in ("jpsi","psi2s","ups1s"):
        for s in d["regions"][reg]["slices"]:
            f=s.get("fit")
            if s.get("usable") and f: o[(reg,round(s["abseta"][0],1),round(s["apt"][0],1))]=f["sigma"]
    return o
a,b,c=idx(full),idx(tr),idx(te)
ks=sorted(set(a)&set(b)&set(c))
r_tr=np.array([b[k]/a[k] for k in ks]); r_te=np.array([c[k]/a[k] for k in ks])
print(f"{len(ks)} cells in all three")
print(f"  train/full  sigma ratio: median {np.median(r_tr):.4f}  mean {r_tr.mean():.4f}")
print(f"  test /full  sigma ratio: median {np.median(r_te):.4f}  mean {r_te.mean():.4f}")
print(f"  test /train sigma ratio: median {np.median(np.array([c[k]/b[k] for k in ks])):.4f}")
print(f"\n  if test < train systematically, a model trained on train anchors will")
print(f"  predict widths that are too large for the test half -> ratio > 1 -> passes")
print(f"  fraction by mass channel:")
for reg in ("jpsi","psi2s","ups1s"):
    rr=[c[k]/b[k] for k in ks if k[0]==reg]
    print(f"    {reg:6s} test/train median {np.median(rr):.4f}  (n={len(rr)})")
out={"n_cells":len(ks),
     "train_over_full_median":float(np.median(r_tr)),
     "test_over_full_median":float(np.median(r_te)),
     "test_over_train_median":float(np.median([c[k]/b[k] for k in ks])),
     "per_region_test_over_train":{reg:float(np.median([c[k]/b[k] for k in ks if k[0]==reg]))
                                   for reg in ("jpsi","psi2s","ups1s")},
     "reading":("the two event halves do not have identical anchor widths. A model fitted on "
                "one half therefore carries a systematic offset when scored against the other, "
                "which is why both held-out arms pass more slices than the all-event arms.")}
pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/half_anchor_offset.json").write_text(json.dumps(out,indent=1),encoding="utf-8")
print("\nwrote results/ml/half_anchor_offset.json")
