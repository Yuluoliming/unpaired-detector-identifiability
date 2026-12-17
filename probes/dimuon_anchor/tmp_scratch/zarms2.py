import glob,json,os
for d0 in sorted(glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/*")):
    f=os.path.join(d0,"hist_validation.json")
    if os.path.exists(f) and ("v29" in d0 or "v30" in d0):
        d=json.load(open(f,encoding="utf-8")); print(os.path.basename(d0),d["overall_primary"]["n_pass"])
