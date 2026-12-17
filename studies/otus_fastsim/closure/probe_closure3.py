import json,os
for st in ['jpsi','psi2s']:
    p='C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure_%s.json'%st
    d=json.load(open(p,encoding='utf-8'))
    print('==',st)
    for k,c in d['cases'].items():
        m=c['merged']; bs=c.get('bootstrap') or {}
        print(' %-28s rel_mu=%+.5f%% rel_sig=%+.5f%% cells=%d flag_mu=%s flag_sig=%s boot(n=%s mu=%.5f+-%.5f sig=%.3f+-%.3f q16=%.3f q84=%.3f)'%(k,m['rel_mu_pct'],m['rel_sigma_pct'],len(c['cells']),c['flag']['mu_significant'],c['flag']['sigma_significant'],bs.get('n_ok'),bs.get('rel_mu_pct_mean',float('nan')),bs.get('rel_mu_pct_err',float('nan')),bs.get('rel_sigma_pct_mean',float('nan')),bs.get('rel_sigma_pct_err',float('nan')),bs.get('rel_sigma_q16',float('nan')),bs.get('rel_sigma_q84',float('nan'))))