import json, statistics
from pathlib import Path
h=json.loads(Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json').read_text())
rows=[]
for reg,blk in h['regions'].items():
    for x in blk['rows']:
        y=dict(x); y['region']=reg; rows.append(y)
for name,sel in [('jpsi',lambda r:r['region']=='jpsi'),('psi2s',lambda r:r['region']=='psi2s'),('ups',lambda r:r['region']=='ups1s'),('in',lambda r:r['region']=='jpsi' and r['ipt'] in (1,2,3)),('out',lambda r:not (r['region']=='jpsi' and r['ipt'] in (1,2,3)))]:
    vals=[r['ratio'] for r in rows if sel(r)]
    print(name,len(vals),repr(statistics.median(vals)))
