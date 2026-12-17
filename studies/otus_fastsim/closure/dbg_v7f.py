import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure.json',encoding='utf-8'))
for reg in ['jpsi','psi2s','ups1s']:
    r=d['regions'][reg]
    print('===',reg, list(r.keys()))
    for k,v in r.items():
        if k=='cases':
            for c,cv in v.items():
                print('  case',c,round(cv.get('rel_mu_pct',0),5),round(cv.get('rel_sigma_pct',0),5),cv.get('flag'))
        else:
            print('  ',k,json.dumps(v,ensure_ascii=False)[:300])