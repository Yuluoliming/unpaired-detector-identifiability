# -*- coding: utf-8 -*-
import json,yaml
print(json.dumps(json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n8_q.json",encoding="utf-8"))["arm_deficit_min"],ensure_ascii=False))
y=yaml.safe_load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml",encoding="utf-8"))
print(json.dumps(y["quantities"]["arm_deficit_min"],ensure_ascii=False))
print(json.dumps(y["quantities"]["fwhm_model_narrower_pct"],ensure_ascii=False))
