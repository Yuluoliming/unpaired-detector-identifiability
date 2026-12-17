import json
for f in ["v26_withz","v26_meanlim","v10_fixedboost","v17_jpsi_only"]:
    d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/"+f+"/hist_validation.json",encoding="utf-8"))
    print(f,d.get("overall_primary"),{k:(v.get("n_pass"),v.get("n_bins"),v.get("median_ratio")) for k,v in d["regions"].items()})
