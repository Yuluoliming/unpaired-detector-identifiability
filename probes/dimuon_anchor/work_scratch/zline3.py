import sys; sys.path.insert(0,'code')
import numpy as np, json
from otus_core import RESONANCES
from ml.fastsim import FastSimulator
from ml.spectra_closure import load_window
from ml.zprior import load as load_prior
from ml.encoder_pair import dimuon_mass
from plots.paper_plots import fit_data_background
anc=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json'))
sim=FastSimulator('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v5_jpsiz.pt', device='cpu', seed=2024)
m0=RESONANCES['z'].mass
sig=anc['regions']['z']['inclusive']['fit']['sigma']
# wider window so the background fit has real sidebands
lo, hi = m0-8*sig, m0+8*sig
d=load_window(lo, hi)
md=d['m']
edges=np.linspace(lo,hi,81); centers=0.5*(edges[:-1]+edges[1:])
hd,_=np.histogram(md,bins=edges); hd=hd.astype(float)
fb=fit_data_background(hd, centers, lo, hi)
bg,popt=fb
sig_net=np.clip(hd-bg,0,None)
print('Z window %.1f-%.1f GeV: %d events; fitted bg total %.3g, net signal %.3g'
      % (lo,hi,md.size,bg.sum(),sig_net.sum()))
zp=load_prior('z')
r=sim.dimuon(zp['pt1'],zp['eta1'],zp['phi1'],zp['q1'],zp['pt2'],zp['eta2'],zp['phi2'],zp['q2'])
ms=dimuon_mass(r['pt1'],r['eta1'],r['phi1'],r['pt2'],r['eta2'],r['phi2'])
hs,_=np.histogram(ms,bins=edges); hs=hs.astype(float)
rows={}
print('%-6s %14s %14s %10s' % ('region','data net frac','sim frac','ratio'))
for lab,a,b in (('core',0,1),('mid',1,3),('tail',3,6)):
    m=(np.abs(centers-m0)>=a*sig)&(np.abs(centers-m0)<=b*sig)
    nd=sig_net[m].sum(); ns=hs[m].sum()
    fd=nd/sig_net.sum(); fs=ns/hs.sum()
    rows[lab]={'data_frac':float(fd),'sim_frac':float(fs),'ratio':float(fs/fd) if fd else float('nan')}
    print('%-6s %14.4f %14.4f %10.3f' % (lab, fd, fs, fs/fd if fd else float('nan')))
# shape KS on net signal vs sim
cd=np.cumsum(sig_net)/sig_net.sum(); cs=np.cumsum(hs)/hs.sum()
full=float(np.max(np.abs(cd-cs)))
print('\nfull-shape KS (net signal vs sim) = %.3f' % full)
json.dump({'window_GeV':[lo,hi],'n_data':int(md.size),
           'fitted_mu':popt[1],'fitted_sigma_MeV':popt[2]*1000,
           'regions':rows,'full_ks':full}, open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/z_lineshape_closure.json','w'), indent=1)
print('wrote results/ml/z_lineshape_closure.json')
