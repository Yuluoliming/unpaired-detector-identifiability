import json, pathlib
import numpy as np
TOL=0.10
for tag,f in (("data","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_fixedboost/hist_validation.json"),
              ("prior","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v12_prior_rw/hist_validation.json")):
    d=json.loads(pathlib.Path(f).read_text(encoding="utf-8"))
    print(f"\n{tag}: regions present = {list(d['regions'])}")
    tot=0;n=0
    for reg in ("jpsi","psi2s","ups1s"):
        rows=d["regions"].get(reg,{}).get("rows",[])
        p=sum(abs(np.log(r["ratio"]))<=TOL for r in rows)
        print(f"   {reg:6s} {p:2d}/{len(rows):<2d}")
        tot+=p; n+=len(rows)
    print(f"   PRIMARY total {tot}/{n}")
    for reg in d["regions"]:
        if reg not in ("jpsi","psi2s","ups1s"):
            print(f"   (extra region {reg}: {len(d['regions'][reg].get('rows',[]))} bins)")
