import json,math
for p in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v17_jpsi_only/hist_validation.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json"]:
    d=json.load(open(p)); print("==",p); print("keys",list(d.keys()))
    for k,v in d.items():
        if isinstance(v,list):
            print(k,"list",len(v),"first",str(v[0])[:300] if v else None)
        elif isinstance(v,dict):
            print(k,"dict keys",list(v.keys())[:10])
