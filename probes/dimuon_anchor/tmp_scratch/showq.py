# -*- coding: utf-8 -*-
import json
q=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/n8_q.json",encoding="utf-8"))
for k in ["arm_deficit_min","arm_deficit_max","arm_median_low","arm_median_high","fwhm_model","fwhm_data_order1","fwhm_data_order2","fwhm_data_order3","fwhm_gauss_offset","fwhm_offset_order1","fwhm_offset_order2","fwhm_offset_order3"]:
    print(k,json.dumps(q[k],ensure_ascii=False))
