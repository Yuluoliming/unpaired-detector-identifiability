# -*- coding: utf-8 -*-
import json
q=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n8_q.json",encoding="utf-8"))
print([k for k in q if "gauss" in k])
print([k for k in q if "gate" in k or "arm" in k])
