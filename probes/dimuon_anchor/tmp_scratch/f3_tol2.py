import json
from pathlib import Path
h=json.loads(Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json').read_text())
s=json.loads(Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json').read_text())
tol=0.1
for name,sel in [('in',lambda r:r['region']=='jpsi' and r['ipt'] in (1,2,3)),('out',lambda r:not (r['region']=='jpsi' and r['ipt'] in (1,2,3)))]:
    rows=[r for r in s['rows'] if sel(r)]
    print(name,len(rows), sum(abs(r['ratio_soft_fit']-1)<=tol for r in rows), sum(abs(r['ratio_fit_fit']-1)<=tol for r in rows))
    print('hist pass', sum(abs(r['ratio']-1)<=tol for r in
        [x for reg in h['regions'].values() for x in reg['rows']] if sel({'region':'x','ipt':0}) or True))
