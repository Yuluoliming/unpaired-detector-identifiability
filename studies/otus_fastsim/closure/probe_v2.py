import json
p=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V2_alpha_n.json',encoding='utf-8'))
print(list(p.keys()))
for k,v in p.items():
    print('---',k,type(v).__name__)
    if isinstance(v,dict): print('   ',list(v.keys())[:15])
dt=p.get('data_tables',{})
for st,v in dt.items():
    print('STATE',st, list(v.keys()))
    tab=v.get('cells') or v
    if isinstance(tab,dict):
        k0=list(tab.keys())[:2]
        print('   sample keys',k0)
        if k0: print('   ',json.dumps(tab[k0[0]],indent=1)[:600])