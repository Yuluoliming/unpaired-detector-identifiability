import json, glob
for f in ['C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/mass_independence_matched.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_background_order.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/binning_sensitivity.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/tail_budget.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json']:
    print('====',f)
    try:
        d=json.load(open(f))
        def walk(x,p=''):
            if isinstance(x,dict):
                for k,v in x.items(): walk(v,p+'/'+str(k))
            elif isinstance(x,list):
                print(p,'list',len(x), (json.dumps(x[0])[:120] if x else ''))
            else:
                print(p,repr(x)[:100])
        walk(d)
    except Exception as e: print('ERR',e)
