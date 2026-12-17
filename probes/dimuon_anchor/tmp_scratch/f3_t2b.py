import json,statistics as st
from pathlib import Path
h=json.loads(Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json').read_text())
s=json.loads(Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json').read_text())
sr={(r['region'],r['ieta'],r['ipt']):r for r in s['rows']}
for reg in ['jpsi','psi2s','ups1s']:
    rows=h['regions'][reg]['rows']
    hh=[r['ratio'] for r in rows]
    sf=[sr[(reg,r['ieta'],r['ipt'])]['ratio_soft_fit'] for r in rows]
    print(reg,'n',len(rows),'hist med',st.median(hh),'soft med',st.median(sf),'hist pass',sum(abs(x-1)<=.1 for x in hh),'soft pass',sum(abs(x-1)<=.1 for x in sf))
ins=[];outs=[];hh_ins=[];hh_outs=[]
for reg in ['jpsi','psi2s','ups1s']:
    for r in h['regions'][reg]['rows']:
        x=sr[(reg,r['ieta'],r['ipt'])]
        (ins if reg=='jpsi' and r['ipt'] in (1,2,3) else outs).append(x['ratio_soft_fit'])
        (hh_ins if reg=='jpsi' and r['ipt'] in (1,2,3) else hh_outs).append(r['ratio'])
print('soft in/out med',st.median(ins),st.median(outs),'hist in/out med',st.median(hh_ins),st.median(hh_outs))
