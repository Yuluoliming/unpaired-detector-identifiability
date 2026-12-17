# -*- coding: utf-8 -*-
import yaml,json
d=yaml.safe_load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml",encoding="utf-8"))
for k in ["closure_soft_pass","jpsi_med_hist" if "jpsi_med_hist" in d["quantities"] else "ref_jpsi","eff_jpsi","scaling_best4_abs"]:
    print(k, json.dumps(d["quantities"][k],ensure_ascii=False,indent=1)[:800])
print(json.dumps(d["occurrences"][0],ensure_ascii=False,indent=1))
