import json, numpy as np
a=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json'))
for src in a['fisher']:
    print('=====', src)
    for k,v in a['fisher'][src].items():
        if isinstance(v,dict):
            print(' ', k, {kk:(round(vv,4) if isinstance(vv,float) else vv) for kk,vv in v.items() if kk in ('marginal_pct','worst_rel_pct','cond_F','cond_Jn','n_cells','cells_used','note')})
        else: print(' ', k, v)
