import sys,numpy as np
sys.path.insert(0,'code')
from ml.fastsim import FastSimulator
from ml.fit_anchors_v2 import TruthMixture,N_PT
from ml.analytic_jacobian import M0
from ml.neural_response import soft_core_sigma
import torch
tm=TruthMixture('jpsi',200000,seed=1000,device='cpu')
for seed in (0,1,2,3):
 sim=FastSimulator('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v26_meanlim.pt',device='cpu',seed=seed)
 out=sim.dimuon(tm.pt1.numpy(),tm.eta1.numpy(),tm.phi1.numpy(),np.ones(tm.n,np.float32),tm.pt2.numpy(),tm.eta2.numpy(),tm.phi2.numpy(),np.ones(tm.n,np.float32))
 ab=0.5*(np.abs(out['eta1'])+np.abs(out['eta2'])); ap=0.5*(out['pt1']+out['pt2'])
 ie=np.clip(np.searchsorted(np.array([0,0.6,1.2,1.8,2.4]),ab,side='right')-1,0,3)
 ip=np.clip(np.searchsorted(np.array([3.5,5,8,15,40,200]),ap,side='right')-1,0,4)
 sel=(ie==0)&(ip==1)
 s,_=soft_core_sigma(torch.as_tensor(out['m'][sel],dtype=torch.float32),M0)
 print(seed,sel.sum(),float(s)*1000)
