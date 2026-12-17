
import sys, numpy as np, torch
sys.path.insert(0,'code')
from pathlib import Path
from otus_core import RESONANCES, rebuild_at_mass_4vec
from ml.neural_response import NeuralResponse
from ml.spectra_closure import load_window
from ml.fastsim import DELIVERED
M0=RESONANCES['jpsi'].mass; MU=0.1056583755
ROOT=Path('.')
d=load_window(M0-0.15,M0+0.15,cap=200_000)
def kin(mu):
    px=mu['px'];py=mu['py'];pz=mu['pz'];pt=np.hypot(px,py)
    return pt, np.arcsinh(pz/np.maximum(pt,1e-12)), np.arctan2(py,px)
def build(pt,eta,phi): return dict(px=pt*np.cos(phi),py=pt*np.sin(phi),pz=pt*np.sinh(eta))
def mass(a,b):
    e=(np.sqrt(a['px']**2+a['py']**2+a['pz']**2+MU**2)+np.sqrt(b['px']**2+b['py']**2+b['pz']**2+MU**2))
    return np.sqrt(np.clip(e**2-(a['px']+b['px'])**2-(a['py']+b['py'])**2-(a['pz']+b['pz'])**2,1e-9,None))
data=mass(build(d['pt1'],d['eta1'],d['phi1']),build(d['pt2'],d['eta2'],d['phi2']))
t1,t2=rebuild_at_mass_4vec(d['pt1'],d['eta1'],d['phi1'],d['pt2'],d['eta2'],d['phi2'],M0)
ck=torch.load(ROOT/'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml'/DELIVERED,map_location='cpu'); state=ck['state_dict'] if 'state_dict' in ck else ck
net=NeuralResponse(n_components=int(state['head_w.weight'].shape[0]),hidden=int(state['trunk.0.weight'].shape[0]),
    n_layers=sum(1 for k in state if k.startswith('trunk.') and k.endswith('.weight')),sig_hi=tuple(float(x) for x in state['sig_hi'].tolist()))
net.load_state_dict(state); net.eval()
sims=[]
for mu,seed,q in ((t1,11,d['q1']),(t2,12,d['q2'])):
    pt,eta,phi=kin(mu); g=torch.Generator().manual_seed(seed)
    with torch.no_grad():
        abc,_=net.sample(torch.as_tensor(np.log(np.maximum(pt,1e-6)),dtype=torch.float32),torch.as_tensor(eta,dtype=torch.float32),torch.as_tensor(q,dtype=torch.float32),generator=g)
    sims.append(build(np.asarray(pt)*(1+abc[:,0].numpy()),eta+abc[:,1].numpy(),phi+abc[:,2].numpy()))
sim=mass(*sims)
apt=0.5*(d['pt1']+d['pt2']); aeta=0.5*(np.abs(d['eta1'])+np.abs(d['eta2']))
def fwhm(h,c):
    h=np.clip(h,0,None); k=int(np.argmax(h)); half=0.5*h[k]
    l=np.where(h[:k+1]<half)[0]; r=np.where(h[k:]<half)[0]
    if not len(l) or not len(r): return float('nan')
    i=l[-1]; j=k+r[0]
    def cr(i0,i1):
        y0,y1=h[i0]-half,h[i1]-half
        return c[i0] if y1==y0 else c[i0]+(c[i1]-c[i0])*(-y0)/(y1-y0)
    return abs(cr(i,i+1)-cr(j-1,j))
edges=np.linspace(M0-0.15,M0+0.15,301); c=0.5*(edges[1:]+edges[:-1])
side=np.abs(c-M0)>0.06
for name,sel in (('ALL',np.ones(len(apt),bool)),
                 ('12 train cells', (apt>=5)&(apt<40)&(aeta<2.4)),
                 ('pT>40', apt>=40), ('pT<5', apt<5)):
    hd,_=np.histogram(data[sel],bins=edges); hs,_=np.histogram(sim[sel],bins=edges)
    bg=np.polyval(np.polyfit(c[side],hd[side],2),c)
    print('%-16s n=%6d  data raw %6.2f  data bgsub %6.2f  sim %6.2f' % (name, sel.sum(), fwhm(hd,c)*1000, fwhm(np.clip(hd-bg,0,None),c)*1000, fwhm(hs,c)*1000))
