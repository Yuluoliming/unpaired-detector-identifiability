# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/z_cellwise_fixedgamma.json",encoding="utf-8"))
for k,c in d["comparisons"].items():
    print(k,"n",c.get("n_data"),"sig",c.get("sigma_data"),"rel",c.get("rel_sigma_data"),"model",c.get("model",{}).get("ratio_model_over_data"),"modelrel",c.get("model",{}).get("reweighted",{}).get("sigma_over_mu"),"ratioz/jpsi",c.get("sigma_ratio_z_over_jpsi"),"relratio",c.get("rel_sigma_ratio_z_over_jpsi"),"diff",c.get("rel_sigma_diff_percent"))
print(json.dumps(d["paper_translation"],ensure_ascii=False)[:1500])
