import json,os
for f in ['V5_4_cz_nominal.json','V5_4_cz_nofsr.json','V1_k5_bootstrap.json','V2_alpha_n.json','V5_2_gen_donor.json','V5_3_fsr_gen.json']:
    p='C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/'+f
    if not os.path.exists(p):
        print(f,'MISSING'); continue
    d=json.load(open(p,encoding='utf-8'))
    if f.startswith('V5_4'):
        m=d['merged']; print(f, 'rel_mu=%.5f%% rel_sigma=%.5f%%'%(m['rel_mu_pct'],m['rel_sigma_pct']),
              'cells',len(d.get('cells',{})),'n_entries_O',d.get('n_entries_O'),'n_entries_E',d.get('n_entries_E'))
    else:
        print(f,'exists', os.path.getsize(p))