import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure.json',encoding='utf-8'))
print('flag_criteria',json.dumps(d['flag_criteria']))
for reg,v in d['regions'].items():
    print('==',reg,'keys',list(v.keys()))
    for k in v:
        s=json.dumps(v[k])
        print('  ',k,':',s[:700])