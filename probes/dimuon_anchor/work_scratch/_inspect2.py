import json,os,re,glob
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/core_shape_compare.json"))
print("core arms:")
for k,v in d["arms"].items(): print(" ",k,v.get("dFWHM_pct"),v.get("dmode_MeV"))
for p in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/peak_offset.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/peak_shape_final.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/peak_position_v7.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/peak_shape_verdict.json"]:
    print("==",p); print(json.dumps(json.load(open(p)))[:1200])
