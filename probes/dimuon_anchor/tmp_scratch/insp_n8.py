# -*- coding: utf-8 -*-
import json
for f,keys in [("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/tail_sweep.json",None),("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_era_numbers.json",None),("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed40_closure_summary.json",None),("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gauge_narrow_window.json",None),("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/band_stability.json",None),("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/split_difference.json",None),("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/gate_a_verdict.json",None)]:
    d=json.load(open(f,encoding="utf-8"))
    print("==",f,list(d.keys()))
    if f.endswith("tail_sweep.json"): print(json.dumps(d["rows"][:1],indent=1)[:800])
    if f.endswith("v26_era_numbers.json"): print(json.dumps({k:(v if not isinstance(v,dict) else list(v.keys())) for k,v in d.get("arms",{}).items()},indent=1)[:1500])
    if f.endswith("seed40_closure_summary.json"): print("n",d.get("n_seeds40"),"row0",json.dumps(d["rows"][0])[:300])
    if f.endswith("gauge_narrow_window.json"): print("windows",list(d["windows"].keys()),"w005",json.dumps(d["windows"]["0.05"])[:500])
    if f.endswith("band_stability.json"): print(json.dumps(d,indent=1)[:1000])
    if f.endswith("split_difference.json"): print(json.dumps(d,indent=1)[:800])
    if f.endswith("gate_a_verdict.json"): print(json.dumps(d,indent=1)[:1600])
