import json, pathlib
d = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/two_truth_routes.json").read_text(encoding="utf-8"))
for k,v in d["per_region"].items():
    print(f"  {k:6s} A {v['A'][0]}/{v['A'][1]}   B {v['B'][0]}/{v['B'][1]}")
print("totals:", d["total"])
s = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed_scatter.json").read_text(encoding="utf-8"))
print("seeds:", s["pass_counts"], "spread", s["spread"], "sd", round(s["per_cell_sd_median"],4))
# corrected_split under conv A
BAND=0.10
import numpy as np
for name,f in (("v10","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_fixedboost/hist_validation.json"),):
    dd=json.loads(pathlib.Path(f).read_text(encoding="utf-8"))
    ins=0; oos=0; nins=0; noos=0
    fitted={(b["region"],b.get("ieta"),b.get("ipt")) for b in json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v10_fixedboost.json").read_text(encoding="utf-8")).get("per_bin",[])}
    for reg in ("jpsi","psi2s","ups1s"):
        for r in dd["regions"].get(reg,{}).get("rows",[]):
            p = abs(r["ratio"]-1)<=BAND
            if (reg,r["ieta"],r["ipt"]) in fitted: ins+=p; nins+=1
            else: oos+=p; noos+=1
    print(f"  {name}: in-sample {ins}/{nins}  out-of-sample {oos}/{noos}  total {ins+oos}/{nins+noos}")
