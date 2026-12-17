# -*- coding: utf-8 -*-
import json,yaml
y=yaml.safe_load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml",encoding="utf-8"))
print(json.dumps(y["quantities"].get("encoder_m_samples"),ensure_ascii=False))
q=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n8_q.json",encoding="utf-8"))
print(json.dumps(q.get("encoder_m_samples"),ensure_ascii=False))
