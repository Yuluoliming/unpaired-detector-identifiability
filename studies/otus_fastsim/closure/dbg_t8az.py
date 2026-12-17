import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_closure_z_nominal.json',encoding='utf-8'))
c=d['cases']['cz__nominal']
m=c.get('merged',c)
print('keys',list(c.keys())[:12])
print('merged',json.dumps(m,ensure_ascii=False)[:800])