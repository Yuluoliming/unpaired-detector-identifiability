import json,sys,numpy as np
sys.stdout.reconfigure(encoding='utf-8')
v8=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V8_uncorrected_partial.json',encoding='utf-8'))
dg=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V8_ups_singlecb_diag.json',encoding='utf-8'))
rows=[]
for lab,c in v8['regions']['ups1s']['cells'].items():
    if not c.get('usable') or 'bkg' not in c or 'mu' not in c['bkg']: continue
    d=dg['cells'].get(lab)
    if not d: continue
    pm=c['bkg']['mu']*1000; ps=c['bkg']['sigma']*1000
    rows.append((lab, 100*(pm-d['mu_MeV'])/d['mu_MeV'], 100*(ps-d['sigma_MeV'])/d['sigma_MeV'], ps, d['sigma_MeV']))
for r in rows: print('%s rel_mu %+.3f%% rel_sig %+.3f%% pred %.1f data %.1f'%r)
a=np.array([r[1] for r in rows]); b=np.array([r[2] for r in rows])
print('mean mu %+.3f sigma %+.3f'%(a.mean(),b.mean()))