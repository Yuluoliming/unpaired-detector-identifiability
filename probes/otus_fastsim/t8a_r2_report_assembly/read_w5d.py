import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a-r2\W5_z_fsr.json',encoding='utf-8'))
print('wall_breakdown', json.dumps(d['wall_breakdown'],ensure_ascii=False))
print('wall_s', d['wall_s'], 'total', d['wall_s_total'])
ep=d['e_prime']
print('eprime keys', list(ep.keys()))
print('fits chi2/ndf:', {cs:{'O':ep['fits']['O'][cs].get('chi2_ndf'),'Eprime':ep['fits'].get('Eprime',ep['fits'].get('E_prime',{})).get(cs,{}).get('chi2_ndf') if isinstance(ep['fits'].get('Eprime',ep['fits'].get('E_prime')),dict) else None} for cs in ('set7',)})
print('all fit keys', list(ep['fits'].keys()))
print('gen extra', list(d['generators'].keys()))
g=d['generators']
for k,v in g.items():
    if isinstance(v,dict) and ('sigma68_GeV' in v): print(' ',k, v.get('n_events'), v.get('median_GeV'), v.get('sigma68_GeV'))
print('pairwise ks keys', list((g.get('pairwise_ks_60_120') or {}).keys()))