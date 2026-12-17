import json,glob,os
for f in glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v30z_fsr*/hist_validation.json")+glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v30_noz*/hist_validation.json"):
    print("==",f,os.path.getsize(f))
    d=json.load(open(f,encoding="utf-8")); print(list(d.keys())); print(json.dumps(d,ensure_ascii=False)[:1200])
