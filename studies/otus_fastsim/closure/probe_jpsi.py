import json,os
p='C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure_jpsi.json'
d=json.load(open(p,encoding='utf-8')) if os.path.exists(p) else {}
print('cases:', list(d.get('cases',{}).keys()))
for k,v in d.get('cases',{}).items():
    m=v['merged']; b=v.get('bootstrap')
    print(k, 'rel_mu=%.5f rel_sig=%.5f'%(m['rel_mu_pct'],m['rel_sigma_pct']), 'flag', v.get('flag'), 'boot', None if b is None else (round(b['rel_mu_pct_mean'],4), round(b['rel_mu_pct_err'],4), round(b['rel_sigma_pct_mean'],3), round(b['rel_sigma_pct_err'],3), b['n_ok']))
for f in ['chain_e_psi2s_v7ebkg_combined.npz']:
    print(f, os.path.exists('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/'+f))