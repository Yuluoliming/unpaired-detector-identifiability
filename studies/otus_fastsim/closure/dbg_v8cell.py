import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V8_uncorrected.json',encoding='utf-8'))
c=d['regions']['jpsi']['cells']['e0_p2']; print(json.dumps(c,indent=1)[:1800])