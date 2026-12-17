import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V8_uncorrected.json',encoding='utf-8'))
print('top keys',list(d.keys()))
print('notes',d.get('notes'))
for reg in ('jpsi','psi2s','ups1s','z'):
    s=d['summary'].get(reg)
    if not s: print(reg,'MISSING'); continue
    print('==',reg,'==')
    for k in ('bkg','nobkg','nofsr'):
        v=s.get(k,{})
        print(' ',k,{kk:round(vv,3) for kk,vv in v.items()} if v and not isinstance(v,dict) else {kk:{'min':round(vv['min'],3),'max':round(vv['max'],3),'mean':round(vv['mean'],3),'n':vv['n']} for kk,vv in v.items()} if v else None)
    print('  fsr_sigma_effect',{kk:round(vv,3) for kk,vv in s.get('fsr_sigma_effect_pct',{}).items()})