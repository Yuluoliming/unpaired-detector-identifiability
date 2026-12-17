
import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder_psi2s_nominal.json',encoding='utf-8'))
b=d['bootstrap']['S5']
print(list(b.keys()))
print(json.dumps(b,ensure_ascii=False)[:800])
