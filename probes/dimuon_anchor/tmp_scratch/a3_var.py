import sys,torch,numpy as np
sys.path.insert(0,'code')
from ml.fastsim import FastSimulator
from ml.fit_anchors_v2 import TruthMixture,sample_bins_v2,N_PT
from ml.analytic_jacobian import M0
from ml.neural_response import soft_core_sigma
tm=TruthMixture('jpsi',200000,seed=1000,device='cpu')
sim=FastSimulator('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v26_meanlim.pt',device='cpu',seed=0)
for seed in (1,2,3,4):
 torch.manual_seed(seed)
 m,flat,_=sample_bins_v2(sim.model,tm)
 b=0*N_PT+1; sel=flat==b
 s,_=soft_core_sigma(m[sel],M0)
 print(seed,float(s)*1000)
