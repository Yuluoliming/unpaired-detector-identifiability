import json,sys
sys.stdout.reconfigure(encoding='utf-8')
c=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure_ups1s_ebkg.json',encoding='utf-8'))['cases']
for k,v in c.items(): print(k, json.dumps(v.get('merged')), v.get('flag'), v.get('n_entries_O'), v.get('n_entries_E'))
print('---V8 rel table---')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V8_uncorrected.json',encoding='utf-8'))
for reg in ('jpsi','psi2s','ups1s','z'):
    print('==',reg)
    for lb,cc in d['regions'][reg]['cells'].items():
        r=cc['rel']; dd=cc['data']
        print('%s D mu %.4f sig %.4f chi2 %.2f | bkg %+8.3f %+8.3f | nobkg %+8.3f %+8.3f | nofsr %+8.3f %+8.3f' % (lb, dd['mu'], dd['sigma'], dd.get('chi2_ndf',float('nan')), r['bkg']['rel_mu_pct'], r['bkg']['rel_sigma_pct'], r['nobkg']['rel_mu_pct'], r['nobkg']['rel_sigma_pct'], r['nofsr']['rel_mu_pct'], r['nofsr']['rel_sigma_pct']))