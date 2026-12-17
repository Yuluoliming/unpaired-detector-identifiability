import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_chain_seed2.json',encoding='utf-8'))
print(list(d.keys()))
for r in d['runs']:
    print('---',r['sigma_phi_injected'])
    print([k for k in r.keys() if k!='training'])
    for k,v in r.items():
        if k not in ('training','anchor_cells') and not isinstance(v,(dict,list)):
            print(' ',k,v)
