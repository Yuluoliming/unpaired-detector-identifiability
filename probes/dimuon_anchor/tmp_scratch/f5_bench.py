import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json'))
bt=d['benchmark_table']
for k,v in bt.items():
    print('ROW',k, json.dumps({kk:vv for kk,vv in v.items() if not isinstance(vv,list)},indent=1))
    for kk,vv in v.items():
        if isinstance(vv,list): print(' list',kk,len(vv),vv[:5])
print('train12_cells', [r['cell'] for r in d['train12_rows']])
print('rows jpsi',len([r for r in d['rows'] if r['region']=='jpsi']))
print('rows psi2s',len([r for r in d['rows'] if r['region']=='psi2s']))
print('rows ups',len([r for r in d['rows'] if r['region']=='ups1s']))
