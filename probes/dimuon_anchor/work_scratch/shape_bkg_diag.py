import json, numpy as np
from pathlib import Path
SUM=json.loads(Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json').read_text())
H=np.load('D:/otus_program_data/dimuon_anchor/hists/anchor_mass_hists.npz')
ETA=np.array([0.0,0.6,1.2,1.8,2.4]); PT=np.array([3.5,5.0,8.0,15.0,40.0,200.0])
def binf(v,e,n): return int(np.clip(np.searchsorted(e,v,side='right')-1,0,n-1))
def cell_hist(region,ieta,ipt):
    h=H['h_'+region][:,ieta,ipt]; e=H['m_edges_'+region]; c=0.5*(e[:-1]+e[1:]); return h.astype(float),c,e
for region in ('jpsi','psi2s','ups1s'):
    print('\n==',region)
    for s in SUM['regions'][region]['slices']:
        if not s.get('usable') or 'fit' not in s: continue
        mu=float(s['fit']['mu']); sig=float(s['fit']['sigma'])
        ie=binf(0.5*(s['abseta'][0]+s['abseta'][1]),ETA,4); ip=binf(0.5*(s['apt'][0]+s['apt'][1]),PT,5)
        h,c,e=cell_hist(region,ie,ip)
        side=np.abs(c-mu)>4*sig
        if side.sum()<10: side=np.abs(c-mu)>3*sig
        deg=2 if side.sum()>=15 else 1
        bg=np.maximum(np.polyval(np.polyfit(c[side],h[side],deg),c),0.0)
        n_sig=h.sum()-bg.sum()
        nsig_core=(h[np.abs(c-mu)<2*sig].sum()-bg[np.abs(c-mu)<2*sig].sum())
        print(f'  eta{s["abseta"]} pt{s["apt"]} n={int(h.sum())} S/B={n_sig/max(bg.sum(),1):.2f} nsig_core={nsig_core:.0f} deg={deg} sidebins={int(side.sum())}')
