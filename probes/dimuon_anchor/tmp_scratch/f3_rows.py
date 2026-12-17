import json
from pathlib import Path
h=json.loads(Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json').read_text())
print('hist keys',list(h))
print(json.dumps(h.get('regions'),indent=1)[:1800])
s=json.loads(Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json').read_text())
print('rows len',len(s['rows']))
print('row keys',list(s['rows'][0]))
print(json.dumps(s['rows'][:3],indent=1)[:1400])
print('closure',json.dumps(s.get('closure'),indent=1)[:800])
print('closure_by_region',json.dumps(s.get('closure_by_region'),indent=1)[:800])
