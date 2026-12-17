import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure_z_drop18.json',encoding='utf-8'))
c=list(d['cases'].values())[0]
print(sorted(c.keys()))
print(json.dumps(c.get('bootstrap'),ensure_ascii=False)[:1500])
print('cells keys',list(c.get('cells',{}).keys())[:10])
one=list(c['cells'].values())[0]
print({k:one[k] for k in one if k in ('rel_mu_pct','rel_sigma_pct','mu_O','mu_E','sigma_O','sigma_E')})