import json
for f in ["angular_mass_scale","fsr_isolation"]:
    d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/"+f+".json",encoding="utf-8")); print("==",f); print(json.dumps(d,ensure_ascii=False)[:5000])
