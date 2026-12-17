import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json'))
print('keys',list(d.keys()))
for k,v in d.items():
    if isinstance(v,list):
        print(k,'list len',len(v),'first',v[0] if v else None)
    elif isinstance(v,dict):
        print(k,'dict keys',list(v.keys())[:20])
    else: print(k,type(v),v)
print('train12_rows',d.get('train12_rows'))
