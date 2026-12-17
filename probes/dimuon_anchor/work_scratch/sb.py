import sys, json; sys.path.insert(0,'code')
import numpy as np
anc=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json'))
z=np.load('D:/otus_program_data/dimuon_anchor/hists/anchor_mass_hists.npz')
print('%-7s %10s %12s %12s %9s' % ('region','total ±3σ','signal ±3σ','bkg ±3σ','S/B'))
out={}
for r in ('jpsi','psi2s','ups1s','z'):
    f=anc['regions'][r]['inclusive']['fit']
    e=z[f'm_edges_{r}']; h=np.asarray(z[f'h_{r}'],float).sum(axis=tuple(range(1,np.asarray(z[f'h_{r}']).ndim)))
    c=0.5*(e[:-1]+e[1:])
    mu,sg=f['mu'],f['sigma']
    sel=np.abs(c-mu)<=3*sg
    total=h[sel].sum()
    sig=f['yield_events']*(0.9973 if r!='z' else 0.9973)
    bkg=max(total-sig,0)
    out[r]={'total_3sigma':float(total),'signal_3sigma':float(sig),'bkg_3sigma':float(bkg),
            'sb_ratio':float(sig/bkg) if bkg>0 else float('inf')}
    print('%-7s %10.3g %12.3g %12.3g %9.3f' % (r,total,sig,bkg,(sig/bkg) if bkg>0 else float('inf')))
json.dump(out, open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/signal_over_background.json','w'), indent=1)
print('\nwrote results/ml/signal_over_background.json')
