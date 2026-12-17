# -*- coding: utf-8 -*-
import json
for p in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/peak_position_v7.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/peak_offset.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/peak_shape_final.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/peak_shape_compare.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fwhm_systematics.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_mixture_fwhm.json"]:
    print("\n=====",p)
    try: d=json.load(open(p,encoding="utf-8"))
    except Exception as e: print("missing",e);continue
    print(json.dumps(d,indent=1)[:3500])
