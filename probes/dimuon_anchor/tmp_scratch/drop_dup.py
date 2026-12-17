# -*- coding: utf-8 -*-
import json
q=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n8_q.json",encoding="utf-8")); q.pop("encoder_m_samples",None)
json.dump(q,open("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n8_q.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
print(len(q))
