import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder_z.json'))
print('status',d.get('status'),'wall',d.get('wall_s'))
print('identity:',json.dumps({k:(v if not isinstance(v,dict) else {kk:(vv if not isinstance(vv,(list,dict)) else f'<{len(vv)} items>') for kk,vv in v.items()}) for k,v in d.get('identity',{}).items()},ensure_ascii=False)[:2500])
ss=d.get('s_scan')
print('s_scan type',type(ss).__name__)
if isinstance(ss,dict):
    for k,v in ss.items(): print(' ',k,json.dumps(v,ensure_ascii=False)[:400])
elif isinstance(ss,list):
    for v in ss[:3]: print(json.dumps(v,ensure_ascii=False)[:400])
print('old_kernel_variant:',json.dumps(d.get('old_kernel_variant'),ensure_ascii=False)[:600])
print('selection:',json.dumps(d.get('selection'),ensure_ascii=False)[:800])
print('settings:',json.dumps({k:v for k,v in d.get('settings',{}).items() if k in ('n_os','cap_per_cell','usable_cells','s_values','seed_rng','seed_bootstrap','reps','bootstrap_bin_gev')},ensure_ascii=False))
print('steps timing:', {k: round((v.get('run') or {}).get('wall_s') or 0,1) for k,v in d['steps'].items()})
