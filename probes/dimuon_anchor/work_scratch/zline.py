import sys; sys.path.insert(0,'code')
import numpy as np, json
from otus_core import RESONANCES
from ml.fastsim import FastSimulator
from ml.spectra_closure import load_window, sideband_weights
from ml.zprior import load as load_prior
from ml.encoder_pair import dimuon_mass
OUT='C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml'
anc=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json'))
sim=FastSimulator('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v5_jpsiz.pt', device='cpu', seed=2024)
m0=RESONANCES['z'].mass
sig=anc['regions']['z']['inclusive']['fit']['sigma']
d=load_window(m0-6*sig, m0+6*sig)
w=sideband_weights(d['m'],m0,sig)
zp=load_prior('z')
r=sim.dimuon(zp['pt1'],zp['eta1'],zp['phi1'],zp['q1'],zp['pt2'],zp['eta2'],zp['phi2'],zp['q2'])
ms=dimuon_mass(r['pt1'],r['eta1'],r['phi1'],r['pt2'],r['eta2'],r['phi2'])
rng=np.random.default_rng(2); ww=np.clip(w,0,None)
keep=rng.random(d['m'].size)<(ww/max(ww.max(),1e-9))
md=d['m'][keep]
print('data(sb-weighted) n=%d  sim n=%d' % (md.size, ms.size))
grid=np.linspace(m0-6*sig, m0+6*sig, 61)
def ks(a,b):
    ha,_=np.histogram(a,bins=grid); hb,_=np.histogram(b,bins=grid)
    return float(np.max(np.abs(np.cumsum(ha/ha.sum())-np.cumsum(hb/hb.sum()))))
rows={}
for lab,lo,hi in (('core',0,1),('mid',1,3),('tail',3,6)):
    g=np.linspace(m0-lo*sig if lo>0 else m0, m0+hi*sig, 25)
    da=md[np.abs(md-m0)>=lo*sig]; da=da[np.abs(da-m0)<=hi*sig]
    sa=ms[np.abs(ms-m0)>=lo*sig]; sa=sa[np.abs(sa-m0)<=hi*sig]
    ha,_=np.histogram(da,bins=g); hb,_=np.histogram(sa,bins=g)
    k=float(np.max(np.abs(np.cumsum(ha/max(ha.sum(),1))-np.cumsum(hb/max(hb.sum(),1)))))
    rows[lab]={'n_data':int(da.size),'n_sim':int(sa.size),'ks':k,
               'frac_data':float(da.size/md.size),'frac_sim':float(sa.size/ms.size)}
    print('  %-5s |d|<%d..%dsigma  n_data %6d  n_sim %6d  KS %.3f  data_frac %.3f  sim_frac %.3f'%(lab,lo,hi,da.size,sa.size,k,da.size/md.size,sa.size/ms.size))
full=ks(md,ms)
print('  full-shape KS %.3f' % full)
# tail fraction beyond 3 sigma
td=float(np.mean(np.abs(md-m0)>3*sig)); ts=float(np.mean(np.abs(ms-m0)>3*sig))
print('  tail fraction (|m-m0|>3sigma): data %.4f  sim %.4f  ratio %.3f'%(td,ts,ts/td))
json.dump({'full_ks':full,'regions':rows,'tail_frac_data':td,'tail_frac_sim':ts,
           'tail_ratio':ts/td}, open(f'{OUT}/z_lineshape_closure.json','w'), indent=1)
print('wrote %s/z_lineshape_closure.json'%OUT)
