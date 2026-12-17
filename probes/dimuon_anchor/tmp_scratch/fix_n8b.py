# -*- coding: utf-8 -*-
import json,yaml
y=yaml.safe_load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml",encoding="utf-8"))
for k in ["arm_deficit_min","arm_deficit_max"]:
    y["quantities"][k].pop("expr",None)
y["quantities"]["fwhm_model_narrower_pct"]["expr"]="(1-q[\"fwhm_model\"]/float(q[\"fwhm_data_raw_69p9\"]))*100"
open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml","w",encoding="utf-8").write(yaml.safe_dump(y,allow_unicode=True,sort_keys=False,width=200))
q=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n8_q.json",encoding="utf-8"))
for k in ["arm_deficit_min","arm_deficit_max"]:
    q[k].pop("expr",None)
q["fwhm_model_narrower_pct"]["expr"]="(1-q[\"fwhm_model\"]/float(q[\"fwhm_data_raw_69p9\"]))*100"
json.dump(q,open("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n8_q.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("ok")
