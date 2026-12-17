import json, numpy as np
from pathlib import Path
from ml.fit_anchors_v2 import HISTS, RESONANCES, load_kinematics
from ml import fsr
from otus_core.physics import rebuild_at_mass_4vec, kin_from_muons
from ml.fastsim import pair_observables

k=fsr.load_kernel('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_kernel_round8_nominal.json')
edges=np.load(HISTS)['m_edges_jpsi']
kin=load_kinematics(float(edges[0]),float(edges[-1]))
rng=np.random.default_rng(1000)
take=rng.integers(0,len(kin['pt1']),size=20000)
m0=RESONANCES['jpsi'].mass
mu1,mu2=rebuild_at_mass_4vec(kin['pt1'][take],kin['eta1'][take],kin['phi1'][take],kin['pt2'][take],kin['eta2'][take],kin['phi2'][take],m0)
u=rng.random(20000)
x1=fsr.sample_x(k,'jpsi',20000,rng); x2=fsr.sample_x(k,'jpsi',20000,rng)
d1,d2=fsr.dress_pair(mu1,mu2,x1,x2)
k1,k2=kin_from_muons(d1),kin_from_muons(d2)
obs=pair_observables(np.asarray(k1['pt']),np.asarray(k1['eta']),np.asarray(k1['phi']),np.asarray(k2['pt']),np.asarray(k2['eta']),np.asarray(k2['phi']))
m=np.asarray(obs['m']); dev=np.abs(m-m0)
print('max dev',dev.max(),'99.9%',np.percentile(dev,99.9),'count>0.01',(dev>0.01).sum(),'count>0.1',(dev>0.1).sum())
pt=np.asarray(obs['pt'])
idx=np.argsort(dev)[-10:][::-1]
for i in idx:
    print(float(dev[i]),float(m[i]),float(pt[i]),float(x1[i]),float(x2[i]))
beta,gamma=fsr._pair_velocity(mu1,mu2)
b2=np.sum(beta*beta,axis=-1)
print('beta2 max',b2.max(),'guard',(b2>0.999999).sum(),'pt max',float(pt.max()))
