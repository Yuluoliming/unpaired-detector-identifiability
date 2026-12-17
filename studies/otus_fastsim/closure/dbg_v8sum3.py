import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V8_uncorrected.json',encoding='utf-8'))
for reg,v in d['regions'].items():
    print('==',reg,'n_used',v['n_used'])
    print('  summary',json.dumps(v['summary'])[:900])
    print('  fsr_sigma_effect',json.dumps(v['fsr_sigma_effect_pct'])[:300])