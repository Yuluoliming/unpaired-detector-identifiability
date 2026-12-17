import sys; sys.path.insert(0,'code')
import numpy as np, json
from otus_core import RESONANCES
from ml.fastsim import FastSimulator
from ml.spectra_closure import load_window
from ml.zprior import load as load_prior
from ml.encoder_pair import dimuon_mass
anc=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json'))
sim=FastSimulator('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v5_jpsiz.pt', device='cpu', seed=2024)
m0=RESONANCES['z'].mass
sig=anc['regions']['z']['inclusive']['fit']['sigma']
d=load_window(m0-6*sig, m0+6*sig)
md=d['m']
# WEIGHTED histograms: signal window +1, sidebands -1 (areas match for a flat bkg)
dabs=np.abs(md-m0)
w=np.zeros_like(md)
w[dabs<=3*sig]=1.0
w[(dabs>3*sig)&(dabs<=6*sig)]=-1.0
zp=load_prior('z')
r=sim.dimuon(zp['pt1'],zp['eta1'],zp['phi1'],zp['q1'],zp['pt2'],zp['eta2'],zp['phi2'],zp['q2'])
ms=dimuon_mass(r['pt1'],r['eta1'],r['phi1'],r['pt2'],r['eta2'],r['phi2'])
print('data window events %d   sim %d' % (md.size, ms.size))
rows={}
edges=np.linspace(m0-6*sig, m0+6*sig, 61)
for lab,lo,hi in (('core',0,1),('mid',1,3),('tail',3,6)):
    sel_d=(np.abs(md-m0)>=lo*sig)&(np.abs(md-m0)<=hi*sig)
    sel_s=(np.abs(ms-m0)>=lo*sig)&(np.abs(ms-m0)<=hi*sig)
    nd=float(w[sel_d].sum()); ns=float(sel_s.sum())
    rows[lab]={'weighted_data':nd,'sim':ns}
print('%-5s %14s %12s' % ('region','weighted data','sim'))
for k,v in rows.items(): print('%-5s %14.4g %12d' % (k, v['weighted_data'], v['sim']))
tot_d=sum(v['weighted_data'] for v in rows.values()); tot_s=sum(v['sim'] for v in rows.values())
print('\n%-5s %12s %12s' % ('region','data frac','sim frac'))
for k,v in rows.items():
    fd=v['weighted_data']/tot_d if tot_d else float('nan'); fs=v['sim']/tot_s
    v['frac_data']=fd; v['frac_sim']=fs
    print('%-5s %12.4f %12.4f' % (k, fd, fs))
# KS on weighted data vs sim over the full window
hd,_=np.histogram(md,bins=edges,weights=w); hs,_=np.histogram(ms,bins=edges)
hd=np.clip(hd,0,None)
cd=np.cumsum(hd)/max(hd.sum(),1); cs=np.cumsum(hs)/max(hs.sum(),1)
full=float(np.max(np.abs(cd-cs)))
print('\nfull-window weighted-shape KS = %.3f' % full)
json.dump({'full_ks':full,'regions':rows,'n_data':int(md.size),'n_sim':int(ms.size)},
          open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/z_lineshape_closure.json','w'), indent=1)
print('wrote results/ml/z_lineshape_closure.json')
