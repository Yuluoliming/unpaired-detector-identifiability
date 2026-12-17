import json
from pathlib import Path
for f in ['C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/family_hist_benchmark.json']:
    d=json.loads(Path(f).read_text())
    print('===',f); print('keys',list(d))
    if f.endswith('baseline_benchmark.json'):
        print('table keys',list(d['table']))
        for k,v in d['table'].items(): print(k, {kk:v[kk] for kk in v if kk!='per_slice'})
    if f.endswith('same_estimator_rerun.json'):
        print('bench keys',list(d['benchmark_table']))
        for k,v in d['benchmark_table'].items():
            print(k, {kk:v[kk] for kk in v if kk not in ('per_slice','slices')})
    if f.endswith('family_hist_benchmark.json'):
        print(json.dumps({k:v for k,v in d.items() if k!='per_slice'},indent=1)[:2500])
        print('per_slice first', (d.get('per_slice') or d.get('slices') or [])[:2])
