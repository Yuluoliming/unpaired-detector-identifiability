# -*- coding: utf-8 -*-
import json
for p in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/angle_residual.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_apT_eta.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/per_event_sigma_phi.json"]:
    print("\n=====",p)
    try: d=json.load(open(p,encoding="utf-8"))
    except Exception as e: print("missing",e);continue
    print(json.dumps(d,indent=1)[:3500])
