import json,os
for st in ['jpsi','psi2s']:
    p='C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure_%s.json'%st
    if not os.path.exists(p): print(st,'MISSING'); continue
    d=json.load(open(p,encoding='utf-8'))
    print('==',st, list(d.keys())[:6])
    for k,v in d['cases'].items():
        m=v['merged']
        bs=v.get('bootstrap')
        print(' ',k,'rel_mu=%.5f%% rel_sigma=%.5f%%'%(m['rel_mu_pct'],m['rel_sigma_pct']),
              'flag',v['flag'], 'boot_n', (bs or {}).get('n_ok'),
              ('boot_mu %.5f±%.5f boot_sig %.4f±%.4f'%(bs['merged']['rel_mu_pct_mean'],bs['merged']['rel_mu_pct_err'],bs['merged']['rel_sigma_pct_mean'],bs['merged']['rel_sigma_pct_err'])) if bs else '')