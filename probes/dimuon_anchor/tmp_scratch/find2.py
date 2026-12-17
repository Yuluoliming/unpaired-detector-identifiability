# -*- coding: utf-8 -*-
for f in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_apT_eta.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_chain.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_chain_seed1.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_chain_seed2.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_anchor_widths.json"]:
    s=open(f,encoding="utf-8").read()
    for v in ["20.57","23.61","14.8","19.6"]:
        i=s.find(v)
        if i>=0: print(f,v,repr(s[max(0,i-120):i+80]))
