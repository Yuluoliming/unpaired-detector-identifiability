import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder.json',encoding='utf-8'))
z=d['z']
print('z keys',list(z))
print('table type',type(z['table']))
print(json.dumps(z['table'],indent=1)[:1500])
print('s_scan',json.dumps(z['s_scan'],indent=1)[:1200])
print('identity_pass',z['identity_pass'])
print('selection',json.dumps(z['selection'])[:300])
print('onia keys',list(d['onia']))
print('criteria',json.dumps(d['criteria'],indent=1)[:800])
print('notes',json.dumps(d['notes'])[:300])
