import json
for fn in ['C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/selection_recheck.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_scaling.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json']:
    print('\n###',fn)
    d=json.load(open(fn))
    print('keys',list(d.keys()))
    for k in ['best','best_cells','floor','best4','median4','k4','selection','subsets']:
        if k in d: print(k,json.dumps(d[k])[:1500])
    if fn.endswith('selection_recheck.json'):
        print(json.dumps(d,indent=1)[:5000])
