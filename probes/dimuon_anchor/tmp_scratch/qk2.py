# -*- coding: utf-8 -*-
import json
q=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n8_q.json",encoding="utf-8"))
for k in ["fwhm_model_gauss","fwhm_data_gauss","gate_arms"]:
    print(k,json.dumps(q[k],ensure_ascii=False))
