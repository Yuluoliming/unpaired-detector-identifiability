import json,glob
for f in sorted(glob.glob('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure_ups1s*.json')):
    d=json.load(open(f,encoding='utf-8'))
    for k,v in d.get('cases',{}).items():
        m=v['merged']; fl=v.get('flag',{})
        print(f.split('\\')[-1], k, 'rel_mu %.4f%%'%m['rel_mu_pct'], 'rel_sigma %.4f%%'%m['rel_sigma_pct'], 'chi2 O/E %.2f/%.2f'%(m['chi2_ndf_O'],m['chi2_ndf_E']), 'flags', fl)
        b=v.get('boot');
        if b: print('   boot n_ok',b.get('n_ok'),'mu %.4f±%.4f'%(b.get('rel_mu_pct_mean',float('nan')),b.get('rel_mu_pct_err',float('nan'))),'sig %.3f±%.3f'%(b.get('rel_sigma_pct_mean',float('nan')),b.get('rel_sigma_pct_err',float('nan'))),'q16/q84 sig',b.get('rel_sigma_q16'),b.get('rel_sigma_q84'))