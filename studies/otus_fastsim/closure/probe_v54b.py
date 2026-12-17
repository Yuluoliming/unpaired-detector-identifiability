import json
for f in ['V5_4_cz_nominal.json','V5_4_cz_nofsr.json']:
    p=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/'+f,encoding='utf-8'))
    for k,c in p['cases'].items():
        m=c['merged']
        print(f,k,'rel_mu=%.5f%% rel_sigma=%.5f%%'%(m['rel_mu_pct'],m['rel_sigma_pct']),
              'muO=%.4f muE=%.4f sigO=%.4f sigE=%.4f'%(m['mu_O'],m['mu_E'],m['sigma_O'],m['sigma_E']),
              'chi2ndfO=%.1f chi2ndfE=%.1f'%(m['chi2_ndf_O'],m['chi2_ndf_E']),
              'flag',c.get('flag'))