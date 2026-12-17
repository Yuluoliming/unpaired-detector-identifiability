import json
for p in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v17_jpsi_only/hist_validation.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json"]:
    d=json.load(open(p)); print(p, d["overall_primary"])
    for r,v in d["regions"].items():
        print(" ",r, "- >", {k:v[k] for k in v if k in ("n_bins","n_pass","pass_fraction","median_ratio")} if isinstance(v,dict) else str(v)[:100])
