import json, numpy as np
from pathlib import Path
SUM=json.loads(Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json').read_text())
H=np.load('D:/otus_program_data/dimuon_anchor/hists/anchor_mass_hists.npz')
ETA=np.array([0.0,0.6,1.2,1.8,2.4]); PT=np.array([3.5,5.0,8.0,15.0,40.0,200.0])
def binf(v,e,n): return int(np.clip(np.searchsorted(e,v,side='right')-1,0,n-1))
for region in ('jpsi','psi2s','ups1s'):
    print('\n==',region)
    for s in SUM['regions'][region]['slices']:
        if not s.get('usable') or 'fit' not in s: continue
        mu=float(s['fit']['mu']); sig=float(s['fit']['sigma'])
        ie=binf(0.5*(s['abseta'][0]+s['abseta'][1]),ETA,4); ip=binf(0.5*(s['apt'][0]+s['apt'][1]),PT,5)
        h=H['h_'+region][:,ie,ip].astype(float); e=H['m_edges_'+region]; c=0.5*(e[:-1]+e[1:])
        side=np.abs(c-mu)>4*sig
        if side.sum()<10: side=np.abs(c-mu)>3*sig
        if side.sum()>=2:
            bg=np.maximum(np.polyval(np.polyfit(c[side],h[side],1),c),0.0)
        else:
            bg=np.full_like(h,float(np.median(h)))
        n_sig=h.sum()-bg.sum()
        print(f'  eta{s["abseta"]} pt{s["apt"]} S/B={n_sig/max(bg.sum(),1):.2f} sidebins={int(side.sum())}')
