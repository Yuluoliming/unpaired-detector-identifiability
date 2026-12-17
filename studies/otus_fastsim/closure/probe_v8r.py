import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V8_uncorrected_partial.json',encoding='utf-8'))
for reg in ('ups1s','z','psi2s'):
    b=d['regions'][reg]; print('==',reg,'n_used',b['n_used'])
    for lab,c in list(b['cells'].items())[:12]:
        print(lab,'usable',c.get('usable'),'pred_sum',c.get('pred_sum'),'yield_counts',c.get('data_yield_counts'),'err',c.get('error'))
        for t in ('bkg','nobkg','nofsr'):
            if t in c: print('   ',t,c[t] if 'error' in c[t] else {k:c[t].get(k) for k in ('mu','sigma','mu_err','sigma_err','converged')})
        print('    rel',c.get('rel'))