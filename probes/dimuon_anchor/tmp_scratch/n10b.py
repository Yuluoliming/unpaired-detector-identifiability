# -*- coding: utf-8 -*-
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/z_cellwise_fixedgamma.json",encoding="utf-8"))
for k in ["headline","crosscheck_v30z_fsr","summary_stats","paper_translation"]:
    print("==",k); print(json.dumps(d.get(k),ensure_ascii=False)[:3000])
print("data_cells type",type(d["data_cells"]),len(d["data_cells"]))
print(json.dumps(d["data_cells"][:2] if isinstance(d["data_cells"],list) else list(d["data_cells"].items())[:2],ensure_ascii=False)[:1500])
print("comparisons keys",list(d["comparisons"].keys()) if isinstance(d["comparisons"],dict) else type(d["comparisons"]))
print(json.dumps(d["comparisons"],ensure_ascii=False)[:2500])
