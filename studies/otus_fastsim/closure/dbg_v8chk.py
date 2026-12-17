import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V8_uncorrected.json',encoding='utf-8'))
for r,v in d['regions'].items():
    print(r,'n_used',v.get('n_used'))
    print('  summary',json.dumps(v.get('summary'),ensure_ascii=False)[:500])
    print('  fsr_eff',json.dumps(v.get('fsr_sigma_effect_pct'))[:300])