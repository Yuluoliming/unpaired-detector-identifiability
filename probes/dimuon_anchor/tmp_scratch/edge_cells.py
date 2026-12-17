import numpy as np, json
from pathlib import Path
ETA=[0,.6,1.2,1.8,2.4]; PT=[3.5,5,8,15,40,200]
REG={'jpsi':(2.55,3.60),'psi2s':(3.45,4.10),'ups1s':(9.00,9.92)}
rows={r:{} for r in REG}
for f in sorted(Path('D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_v1').glob('part-*.npz')):
    z=np.load(f); pt1=z['pt1']; pt2=z['pt2']; e1=z['eta1']; e2=z['eta2']; m=z['m']
    apt=.5*(pt1+pt2); ab=.5*(np.abs(e1)+np.abs(e2))
    ie=np.clip(np.searchsorted(ETA,ab,side='right')-1,0,3); ip=np.clip(np.searchsorted(PT,apt,side='right')-1,0,4)
    for r,(lo,hi) in REG.items():
        s=(m>=lo)&(m<hi)
        for a,b in zip(ie[s],ip[s]):
            k=(int(a),int(b)); rows[r][k]=rows[r].get(k,0)+1
out={}
for r in REG:
    top={f'{a},{b}':n for (a,b),n in rows[r].items() if b==4 and n>0}
    out[r]={'total':sum(rows[r].values()),'top_edge_total':sum(top.values()),'top_edge_cells':top}
print(json.dumps(out,indent=1))
