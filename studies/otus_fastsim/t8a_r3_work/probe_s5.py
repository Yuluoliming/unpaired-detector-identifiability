
import json,sys
sys.stdout.reconfigure(encoding='utf-8')
for r in ('jpsi','psi2s','ups'):
    d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder_%s_nominal.json'%r,encoding='utf-8'))
    st=d['steps']
    print(r, {k:(round(st[k]['rel_sigma_pct'],4),round(st[k]['rel_mu_pct'],4)) for k in ('S1','S3b','S4','S5') if k in st})
    print('  S6', st.get('S6',{}).get('n_entries'), round(st.get('S6',{}).get('rel_sigma_pct',0),3) if 'S6' in st else None)
    b=d.get('bootstrap') or {}
    print('  boot keys', list(b.keys())[:3], 'S5sig', (b.get('S5') or {}).get('significant_sigma'), (b.get('S5') or {}).get('delta_sigma_sd_pct'))
