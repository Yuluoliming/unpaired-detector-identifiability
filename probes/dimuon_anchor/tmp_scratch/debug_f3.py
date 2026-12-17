import sys, numpy as np
sys.path.insert(0,'code')
from ml.spectra_closure import load_window
from otus_core import M_MU, RESONANCES, rebuild_at_mass_4vec
from ml.rebuild_preserved_quantities import pair_kinematics
M0=RESONANCES['jpsi'].mass
k=load_window(M0-.15,M0+.15,cap=20000)
c={x:np.asarray(k[x],float) for x in ('pt1','eta1','phi1','pt2','eta2','phi2')}
a=pair_kinematics(c['pt1'],c['eta1'],c['phi1'],c['pt2'],c['eta2'],c['phi2'])
t1,t2=rebuild_at_mass_4vec(c['pt1'],c['eta1'],c['phi1'],c['pt2'],c['eta2'],c['phi2'],M0)
px=t1['px']+t2['px']; py=t1['py']+t2['py']; pz=t1['pz']+t2['pz']; e=t1['e']+t2['e']
pt2=np.hypot(px,py); m2=np.sqrt(np.maximum(e*e-px*px-py*py-pz*pz,0))
d=np.abs(pt2/a['pt'] - M0/a['mass'])
i=int(np.argmax(d))
print('max',d[i],'idx',i)
for n,v in [('pt',a['pt'][i]),('mass',a['mass'][i]),('eta1',c['eta1'][i]),('pt1',c['pt1'][i]),('eta2',c['eta2'][i]),('pt2',c['pt2'][i]),('after pt',pt2[i]),('after m',m2[i])]: print(n,v)
print('ratio',pt2[i]/a['pt'][i],'scale',M0/a['mass'][i], 'after mass/M0-1',m2[i]/M0-1)
