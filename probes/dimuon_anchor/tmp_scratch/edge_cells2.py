import numpy as np, json
from pathlib import Path
ETA=[0,.6,1.2,1.8,2.4]
REG={'jpsi':(2.55,3.60),'psi2s':(3.45,4.10),'ups1s':(9.00,9.92)}
rows={r:{} for r in REG}; totals={r:0 for r in REG}
for f in sorted(Path('D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_v1').glob('part-*.npz')):
    z=np.load(f); pt1=z['pt1']; pt2=z['pt2']; e1=z['eta1']; e2=z['eta2']; m=z['m']
    apt=.5*(pt1+pt2); ab=.5*(np.abs(e1)+np.abs(e2))
    ie=np.clip(np.searchsorted(ETA,ab,side='right')-1,0,3)
    for r,(lo,hi) in REG.items():
        s=(m>=lo)&(m<hi)
        totals[r]+=int(s.sum())
        s2=s&(apt>=200.0)
        for a in ie[s2]: rows[r][int(a)]=rows[r].get(int(a),0)+1
out={r:{'total':totals[r],'out_of_grid':sum(rows[r].values()),'by_eta':rows[r]} for r in REG}
print(json.dumps(out,indent=1))
