import sys, numpy as np
sys.path.insert(0,'code')
from ml.spectra_closure import load_window
from otus_core import M_MU, RESONANCES, rebuild_at_mass_4vec
from ml.rebuild_preserved_quantities import pair_kinematics
M0=RESONANCES['jpsi'].mass
k=load_window(M0-.15,M0+.15,cap=20000)
c={x:np.asarray(k[x],float) for x in ('pt1','eta1','phi1','pt2','eta2','phi2')}
t1,t2=rebuild_at_mass_4vec(c['pt1'],c['eta1'],c['phi1'],c['pt2'],c['eta2'],c['phi2'],M0)
def to_kin(mu):
    pt=np.hypot(mu['px'],mu['py']); phi=np.arctan2(mu['py'],mu['px']); eta=np.arcsinh(mu['pz']/np.maximum(pt,1e-300)); return pt,eta,phi
rp1,re1,rph1=to_kin(t1); rp2,re2,rph2=to_kin(t2)
a=pair_kinematics(c['pt1'],c['eta1'],c['phi1'],c['pt2'],c['eta2'],c['phi2'])
b=pair_kinematics(rp1,re1,rph1,rp2,re2,rph2)
d=np.abs(b['pt']/a['pt'] - M0/a['mass'])
print('via to_kin max', d.max(), 'rms', np.sqrt(np.mean(d**2)))
i=int(np.argmax(d)); print('idx',i,'pt',a['pt'][i],'after',b['pt'][i],'ratio',b['pt'][i]/a['pt'][i],'scale',M0/a['mass'][i], 'diff',d[i])
