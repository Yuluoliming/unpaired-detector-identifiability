import json,sys
sys.stdout.reconfigure(encoding='utf-8')
o=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y8_t4e1_check.json',encoding='utf-8'))
q=o['q1_field_provenance']
print('q1 keys:',list(q.keys()))
for k,v in q.items():
    if isinstance(v,dict) and ('3-9' in k or '3_9' in k or 'simulation' in k):
        print(k, json.dumps(v,ensure_ascii=False,indent=1))
print()
print('q2 keys:',list(o['q2_ratios'].keys()))
print('files roles:',[(f['path'].split('/')[-1],f.get('role')) for f in o['files']])
