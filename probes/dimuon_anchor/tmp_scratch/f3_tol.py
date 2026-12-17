import json
from pathlib import Path
h=json.loads(Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json').read_text())
s=json.loads(Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json').read_text())
print('hist tolerance',h['tolerance'],'primary',json.dumps(h['primary_criteria'],indent=1))
print('same tol',s['tolerance'])
for reg in ['jpsi','psi2s','ups1s']:
    print(reg,'hist', {k:v for k,v in h['regions'][reg].items() if k!='rows'})
    print(reg,'same',json.dumps(s['closure_by_region'][reg],indent=0)[:400])
# count pass in sample/out with log criterion
import math
tol=h['tolerance']
for name,sel in [('in',lambda r:r['region']=='jpsi' and r['ipt'] in (1,2,3)),('out',lambda r:not (r['region']=='jpsi' and r['ipt'] in (1,2,3)))]:
    rows=[r for r in s['rows'] if sel(r)]
    print(name,len(rows),
          sum(abs(math.log(r['ratio_soft_fit']))<tol for r in rows),
          sum(abs(math.log(r['ratio_fit_fit']))<tol for r in rows))
