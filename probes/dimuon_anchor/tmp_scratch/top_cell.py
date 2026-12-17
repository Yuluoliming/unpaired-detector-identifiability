import numpy as np, json
from pathlib import Path
ETA=[0,.6,1.2,1.8,2.4]; PT=[3.5,5,8,15,40,200]
REG={'jpsi':(2.55,3.60),'psi2s':(3.45,4.10),'ups1s':(9.00,9.92)}
out={r:{} for r in REG}
for f in sorted(Path('D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_v1').glob('part-*.npz')):
    z=np.load(f); pt1=z['pt1']; pt2=z['pt2']; e1=z['eta1']; e2=z['eta2']; m=z['m']
    apt=.5*(pt1+pt2); ab=.5*(np.abs(e1)+np.abs(e2))
    ie=np.clip(np.searchsorted(ETA,ab,side='right')-1,0,3)
    for r,(lo,hi) in REG.items():
        base=(m>=lo)&(m<hi)
        for a in range(4):
            s=base&(ie==a)&(apt>=40.0)
            o=out[r].setdefault(str(a),{'top_cell':0,'out_of_grid':0})
            o['top_cell']+=int(s.sum()); o['out_of_grid']+=int((s&(apt>=200.0)).sum())
for r in out:
    for a,o in out[r].items(): o['fraction']=o['out_of_grid']/o['top_cell'] if o['top_cell'] else None
print(json.dumps(out,indent=1))
