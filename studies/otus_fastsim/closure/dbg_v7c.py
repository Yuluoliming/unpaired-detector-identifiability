import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure.json',encoding='utf-8'))
print(sorted(d.keys()))
for k,v in d.items():
    if k=='cases': continue
    print(k,'=',json.dumps(v,ensure_ascii=False)[:700])