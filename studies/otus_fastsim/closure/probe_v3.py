import json
v3=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V3_z_errors.json',encoding='utf-8'))
print(type(v3['cells']))
c=v3['cells']
if isinstance(c,list):
    print(len(c)); print(json.dumps(c[0],indent=1)[:900])
else:
    print(list(c.keys())[:5]); print(json.dumps(c[list(c.keys())[0]],indent=1)[:900])