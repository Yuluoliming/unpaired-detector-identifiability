import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V8_uncorrected.json',encoding='utf-8'))
for r in ['jpsi','psi2s']:
    c=d['regions'][r]['cells']
    print(r)
    for k,v in sorted(c.items()):
        rel=v.get('rel',{}).get('bkg',{})
        print(' ',k,'rel_mu',round(rel.get('rel_mu_pct',float('nan')),3),'rel_sig',round(rel.get('rel_sigma_pct',float('nan')),3),'usable',v.get('usable'))