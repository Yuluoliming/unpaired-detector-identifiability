import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder.json',encoding='utf-8'))
print('keys',list(d))
print('status',d.get('status'))
print('inputs',list(d.get('inputs',{})))
for reg,v in (d.get('onia') or {}).items():
    print(reg,'keys',list(v))
    t=v.get('table') or []
    print(' rows',len(t))
    for row in t:
        print('  ',row.get('step'),row.get('rel_mu_pct'),row.get('rel_sigma_pct'),row.get('delta_sigma_pct'),row.get('err_sigma_pct'),row.get('significant_sigma'))
    print(' identity',v.get('identity_pass'),'window',v.get('window'))
z=d.get('z') or {}
print('z keys',list(z))
for row in (z.get('table') or []):
    print('  Z',row.get('step'),row.get('mu_GeV'),row.get('sigma_GeV'),row.get('rel_mu_pct'),row.get('rel_sigma_pct'))
print('s_scan',json.dumps(z.get('s_scan'))[:400])
print('pt_dependence',json.dumps(d.get('pt_dependence'))[:400])
print('L7',json.dumps(d.get('L7'))[:200])
print('criteria',json.dumps(d.get('criteria'))[:400])
