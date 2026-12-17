import json
p=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V5_4_cz_nominal.json',encoding='utf-8'))
print(list(p.keys()))
print(json.dumps(p.get('merged') or p.get('cases'), indent=1)[:1200])