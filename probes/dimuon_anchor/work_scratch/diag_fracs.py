import sys, json; sys.path.insert(0,'code')
import numpy as np
from ml.shape_objective import ETA_EDGES, PT_EDGES, N_ETA, N_PT, C_FRACS, MIN_WINDOW, _bin_of, SUMMARY, HISTS
summ=json.loads(SUMMARY.read_text(encoding='utf-8')); hz=np.load(HISTS)
spec=summ['regions']['z']; h=hz['h_z']; edges=hz['m_edges_z']; centers=0.5*(edges[:-1]+edges[1:])
print("Z usable slices: fraction ladder at c*sigma\n")
for s in spec['slices']:
    if not s.get('usable') or s['n_window']<MIN_WINDOW: continue
    f=s['fit']; sigma=float(f['sigma']); mu=float(f['mu'])
    ieta=_bin_of(0.5*(s['abseta'][0]+s['abseta'][1]),ETA_EDGES,N_ETA)
    ipt=_bin_of(0.5*(s['apt'][0]+s['apt'][1]),PT_EDGES,N_PT)
    counts=h[:,ieta,ipt].astype(float)
    nb=max(3,len(counts)//8); bkg=float(np.median(np.r_[counts[:nb],counts[-nb:]]))
    sig=np.clip(counts-bkg,0.0,None)
    fr=[float(sig[(centers>=mu-c*sigma)&(centers<=mu+c*sigma)].sum()/sig.sum()) for c in C_FRACS]
    fails=[]
    if not all(0<x<=1 for x in fr): fails.append('range')
    if any(b<=a for a,b in zip(fr,fr[1:])): fails.append('not-increasing')
    if not (0.45<fr[1]<0.85): fails.append(f'fracs[1]={fr[1]:.3f} not in (0.45,0.85)')
    if fr[2]>0.995: fails.append('fracs[2]>0.995')
    print(f"  abseta={s['abseta']} sigma={sigma*1000:.0f}MeV")
    print(f"    fracs={[round(x,3) for x in fr]}")
    print(f"    -> {'REJECT: '+ '; '.join(fails) if fails else 'KEEP'}")
