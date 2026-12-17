import json, pathlib
import numpy as np
new = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_fixedboost/hist_validation.json").read_text(encoding="utf-8"))
old_split = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_in_out_of_sample.json").read_text(encoding="utf-8"))
print("split keys:", list(old_split.keys())[:8])
# the 12 fitted bins are the J/psi bins present in the v10 fit report
fit = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v10_fixedboost.json").read_text(encoding="utf-8"))
fitted = {(b["region"], b.get("ieta"), b.get("ipt")) for b in fit.get("per_bin", [])}
print("fitted bins:", len([b for b in fit.get("per_bin", []) if b.get("region")=="jpsi"]))
TOL=0.10
ins=[]; oos=[]
for reg, blk in new.get("regions",{}).items():
    for r in blk.get("rows",[]):
        key=(reg, r["ieta"], r["ipt"])
        pas = abs(np.log(r["ratio"]))<=TOL
        (ins if key in fitted else oos).append((key,pas,r["ratio"]))
print(f"  in-sample (fitted) : {sum(p for _,p,_ in ins)}/{len(ins)}")
print(f"  out-of-sample      : {sum(p for _,p,_ in oos)}/{len(oos)}")
print(f"  total              : {sum(p for _,p,_ in ins)+sum(p for _,p,_ in oos)}/{len(ins)+len(oos)}")
med=lambda v: float(np.median([x for _,_,x in v])) if v else float('nan')
print(f"  medians: in {med(ins):.4f}  out {med(oos):.4f}")
out={"in_sample":{"pass":int(sum(p for _,p,_ in ins)),"n":len(ins),"median":med(ins)},
     "out_of_sample":{"pass":int(sum(p for _,p,_ in oos)),"n":len(oos),"median":med(oos)},
     "total":{"pass":int(sum(p for _,p,_ in ins)+sum(p for _,p,_ in oos)),
              "n":len(ins)+len(oos)},
     "note":"recomputed from v10_fixedboost/hist_validation.json using the same fitted-bin definition"}
pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/corrected_split.json").write_text(json.dumps(out,indent=1),encoding="utf-8")
print("wrote results/ml/corrected_split.json")
