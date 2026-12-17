import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure_ups1s_nos100.json',encoding='utf-8'))
for k,v in d['cases'].items():
    m=v['merged']; b=v.get('boot')
    print(k,'mu_O %.9f mu_E %.9f sig_O %.9f sig_E %.9f'%(m['mu_O'],m['mu_E'],m['sigma_O'],m['sigma_E']))
    print(' rel_mu %.5f%% rel_sigma %.5f%% chi2 %.2f/%.2f flags %s'%(m['rel_mu_pct'],m['rel_sigma_pct'],m['chi2_ndf_O'],m['chi2_ndf_E'],v.get('flag')))
    if b: print(' boot n_ok',b['n_ok'],'mu %.5f±%.5f'%(b['rel_mu_pct_mean'],b['rel_mu_pct_err']),'sig %.4f±%.4f'%(b['rel_sigma_pct_mean'],b['rel_sigma_pct_err']),'sig q16/q84',b['rel_sigma_q16'],b['rel_sigma_q84'],'mu q16/q84',b['rel_mu_q16'],b['rel_mu_q84'])