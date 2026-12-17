import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V5_1_kernel_roundtrip.json',encoding='utf-8'))
print('top keys', list(d.keys()))
print(json.dumps(d.get('conclusion',{}),indent=1)[:2500])
for k in d:
    if 'state' in k.lower() or k in ('samples','results'):
        print('--',k, type(d[k]))
print(json.dumps({k:v for k,v in d.items() if k!='conclusion'},indent=1)[:2500])