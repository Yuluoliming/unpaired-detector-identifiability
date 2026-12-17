import json
from pathlib import Path
def walk(o,pre='',depth=0):
    if depth>2: return
    if isinstance(o,dict):
        for k,v in list(o.items())[:30]:
            t=type(v).__name__
            if isinstance(v,(dict,list)): print(pre+k, t, len(v))
            else: print(pre+k, t, repr(v)[:100])
    elif isinstance(o,list):
        print(pre+'[list]',len(o)); 
        if o: walk(o[0],pre+'  ',depth+1)
for fn in ['C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json']:
    print('\n###',fn)
    d=json.load(open(fn))
    walk(d)
    print('top keys',list(d.keys()))
