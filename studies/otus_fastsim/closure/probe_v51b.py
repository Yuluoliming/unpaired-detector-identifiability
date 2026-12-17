import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V5_1_kernel_roundtrip.json',encoding='utf-8'))
for s in ('z','jpsi','ups1s'):
    print('==',s, list(d[s].keys()))
    print(' own_entry keys', list(d[s].get('own_entry',{}).keys()))
    print(' random_entry keys', list(d[s].get('random_entry',{}).keys()))
print('random entry z:', json.dumps(d['z'].get('random_entry',{}),indent=1)[:1200])