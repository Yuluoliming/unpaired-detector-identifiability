import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V1_k5_bootstrap.json',encoding='utf-8'))
print('repro',json.dumps(d['reproduction'],ensure_ascii=False)[:1200])
print('status',d['status'])
print('sens keys',list(d['sensitivity'].keys()))
for k,v in d['sensitivity'].items(): print(' ',k,v['n_measured'],v['n_abs_pull_ge_3'],v.get('ref_mask_mode'),v.get('err_mode'))
print('common n_entries',d['common_measured_set']['n_entries'])
print('both scope ipt0',json.dumps(d['headline']['requested_three_conventions']['both']['jpsi_psi2s_ipt0']))