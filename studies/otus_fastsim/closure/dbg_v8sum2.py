import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V8_uncorrected.json',encoding='utf-8'))
regs=d['regions']; print('regions',list(regs.keys()))
for reg,v in regs.items():
    print('==',reg,'== keys',list(v.keys()))
    print('  meta',{k:v[k] for k in v if not isinstance(v[k],(dict,list))})
    for k in ('bkg','nobkg','nofsr'):
        if k in v and isinstance(v[k],dict):
            print('  ',k,json.dumps(v[k])[:600])