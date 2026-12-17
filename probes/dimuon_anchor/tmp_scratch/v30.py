import json,glob
for f in glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v30z_fsr*/hist_validation.json"):
    d=json.load(open(f,encoding="utf-8")); print(f, d.get("overall_primary",{}).get("n_pass"), d.get("overall_primary",{}).get("n_bins"))
