import json,statistics as st
from pathlib import Path
d=json.loads(Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json').read_text())
rows=d['rows']
def agg(rs):
    sf=[r['ratio_soft_fit'] for r in rs]
    hh=[r['ratio_fit_fit'] for r in rs]
    return dict(n=len(rs),soft_pass=sum(abs(x-1)<=0.1 for x in sf),hist_pass=sum(abs(x-1)<=0.1 for x in hh),med_hist=st.median(hh),med_soft=st.median(sf))
for reg in ['jpsi','psi2s','ups1s']:
    print(reg,agg([r for r in rows if r['region']==reg]))
ins=[r for r in rows if r['region']=='jpsi' and r['ipt'] in (1,2,3)]
outs=[r for r in rows if not (r['region']=='jpsi' and r['ipt'] in (1,2,3))]
print('in',agg(ins)); print('out',agg(outs)); print('all',agg(rows))
