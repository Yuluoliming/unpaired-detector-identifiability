import json,sys
sys.stdout.reconfigure(encoding='utf-8')
ORDER=['O','S0','S1','S2','S3a','S3b','S4','S5','S6']
for r in ['jpsi','psi2s','ups']:
    d=json.load(open(rf'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder_{r}_nominal.json'))
    print('='*20,r,'wall',round(d.get('wall_s') or 0,1))
    print('args',{k:v for k,v in d.get('args',{}).items() if k in ('cap_per_cell','n_os','n_boot','s6','tag')})
    idt=d.get('identity',{})
    print('identity keys',list(idt.keys()))
    print(json.dumps({k:v for k,v in idt.items() if not isinstance(v,(list,dict))},ensure_ascii=False))
    w=d.get('window',{}); print('window',w)
    print('truth',d.get('truth'))
    print(f"{'step':5s} {'n_ent':>9s} {'mu_MeV':>9s} {'sig_MeV':>8s} {'rel_mu%':>8s} {'rel_sig%':>9s} {'chi2':>7s} {'conv':>5s} {'atb':>5s}")
    for s in ORDER:
        e=d['steps'].get(s)
        if not e: print(s,'MISSING'); continue
        print(f"{s:5s} {e.get('n_entries'):9d} {e.get('mu_MeV'):9.2f} {e.get('sigma_MeV'):8.3f} {e.get('rel_mu_pct'):8.4f} {e.get('rel_sigma_pct'):9.4f} {str(e.get('chi2_ndf'))[:7]:>7s} {str(e.get('converged'))[:5]:>5s} {str(e.get('at_bound'))[:5]:>5s}")
    print('s6 extras', json.dumps({k:v for k,v in (d['steps'].get('S6') or {}).items() if k not in ('desc',)},ensure_ascii=False)[:600])
