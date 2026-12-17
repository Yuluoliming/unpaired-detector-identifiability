import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V1_k5_bootstrap.json',encoding='utf-8'))
for k in ['headline','variants','sensitivity','original_22_survival','common_measured_set','bootstrap','notes','runtime_s']:
    print('=====',k)
    print(json.dumps(d[k],ensure_ascii=False,indent=1)[:2500])