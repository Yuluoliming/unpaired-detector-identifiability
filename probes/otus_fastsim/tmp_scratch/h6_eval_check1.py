
import json,os,hashlib
d=json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T6/H6_b0_crossprocess.json',encoding='utf-8'))
print('seed',d['seed'],'sampling.seed',d['sampling']['seed'],'mmd',d['mmd_max_points'])
print('params.sha256',d['params']['sha256'])
print('reference',d['reference']['n'],d['reference']['sha256'][:16])
# actual params file sha
h=hashlib.sha256(open(r'D:/otus_program_data/otus_fastsim/artifacts/b0_gauss_params_v1.json','rb').read()).hexdigest()
print('actual params sha',h,'match',h==d['params']['sha256'])
for r in d['records']:
    k=r['record_key']; b=r['b0_vs_truth']; t=r['truth_vs_12353_val']
    cb=r['truth_stats']['cells_d4']
    print(k,'status',r['status'])
    print('  n_rows',r['n_rows'],'pass',r['n_rows_pass_dxy'],'cutB',r['n_rows_cut_b'])
    print('  truth_stats.cells_d4 keys',list(cb.keys()),'in',cb.get('n_in_grid'),'out',cb.get('n_outside'))
    print('  b0_vs cells',len(b['cells']),'sumNtruth',sum(c['N_truth'] for c in b['cells']),'sumNmodel',sum(c['N_model'] for c in b['cells']),'n_truth',b['n_truth'],'n_model',b['n_model'],'seed',b['seed'])
    print('  tv cells',len(t['cells']),'sumNtruth',sum(c['N_truth'] for c in t['cells']),'sumNmodel',sum(c['N_model'] for c in t['cells']),'n_truth',t['n_truth'],'n_model',t['n_model'],'seed',t['seed'])
    print('  first/last labels',b['cells'][0]['label'],b['cells'][-1]['label'],b['cells'][-1]['cell'])
print('ref meta:')
mp=r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T6/cache_h4/sample_b0_val_meta.json'
print(open(mp,encoding='utf-8').read()[:1500] if os.path.exists(mp) else 'MISSING')
