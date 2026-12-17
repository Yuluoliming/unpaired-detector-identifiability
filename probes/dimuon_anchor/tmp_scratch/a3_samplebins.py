import sys,json,torch,numpy as np
sys.path.insert(0,'code')
from ml.fastsim import FastSimulator
from ml.fit_anchors_v2 import TruthMixture,sample_bins_v2,ETA_EDGES,PT_EDGES,N_PT
from ml.analytic_jacobian import M0
from ml.neural_response import soft_core_sigma
tm=TruthMixture('jpsi',200000,seed=1000,device='cpu')
sim=FastSimulator('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v26_meanlim.pt',device='cpu',seed=0)
torch.manual_seed(123)
m,flat,_=sample_bins_v2(sim.model,tm)
for ie,ip in [(0,1),(0,2),(0,3),(1,1),(1,2),(1,3)]:
 b=ie*N_PT+ip; sel=flat==b
 s,mu=soft_core_sigma(m[sel],M0)
 print((ie,ip),int(sel.sum()),float(s)*1000)
