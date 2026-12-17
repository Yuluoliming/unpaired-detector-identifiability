import sys; sys.path.insert(0,'code')
import numpy as np
from otus_core import RESONANCES, kin_from_muons, lorentz_boost_dimuon
from ml.encoder import BayesEncoder
from ml.encoder_kinfit import encode_kinfit, core_scales, wrap
from ml.fastsim import FastSimulator, pair_observables
from ml.encoder_kinfit import load_kin

CKPT='C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v5_jpsiz.pt'
sim=FastSimulator(CKPT, device='cpu', seed=2024)
m0=RESONANCES['jpsi'].mass
e=np.load('D:/otus_program_data/dimuon_anchor/hists/anchor_mass_hists.npz')['m_edges_jpsi']
kin=load_kin(float(e[0]), float(e[-1]), 120000)
rng=np.random.default_rng(7); n=40000
take=rng.choice(kin['pt1'].size, n, replace=False)
obs=pair_observables(kin['pt1'][take],kin['eta1'][take],kin['phi1'][take],
                     kin['pt2'][take],kin['eta2'][take],kin['phi2'][take])
eta1_cm=0.5*(kin['eta1'][take]-kin['eta2'][take]); phi1_cm=wrap(kin['phi1'][take]-obs['phi'])
mu1,mu2=lorentz_boost_dimuon(obs['pt'],obs['y'],obs['phi'],m0,eta1_cm,phi1_cm)
t1,t2=kin_from_muons(mu1),kin_from_muons(mu2)
r=sim.dimuon(t1['pt'],t1['eta'],t1['phi'],kin['q1'][take],t2['pt'],t2['eta'],t2['phi'],kin['q2'][take])
reco={'pt1':r['pt1'],'eta1':r['eta1'],'phi1':r['phi1'],'q1':kin['q1'][take],
      'pt2':r['pt2'],'eta2':r['eta2'],'phi2':r['phi2'],'q2':kin['q2'][take]}
enc=BayesEncoder(CKPT, region='jpsi')
out=encode_kinfit(enc, reco, m0)

def res(est, tru): return (est-tru)/tru
a1t, a2t = res(reco['pt1'], t1['pt']), res(reco['pt2'], t2['pt'])     # true residuals
b1t, b2t = reco['eta1']-t1['eta'], reco['eta2']-t2['eta']
c1t, c2t = wrap(reco['phi1']-t1['phi']), wrap(reco['phi2']-t2['phi'])
# applied corrections
u_true = 0.5*(res(out['pt1'],reco['pt1'])+res(out['pt2'],reco['pt2']))
v_true = 0.5*(res(out['pt1'],reco['pt1'])-res(out['pt2'],reco['pt2']))
w_true = 0.5*(wrap(out['phi1']-reco['phi1'])-wrap(out['phi2']-reco['phi2']))
x_true = 0.5*((out['eta1']-reco['eta1'])-(out['eta2']-reco['eta2']))
# ideal corrections (what would make reco -> truth)
u_ideal = -0.5*(a1t+a2t)/(1+0.5*(a1t+a2t))
v_ideal = -0.5*(a1t-a2t)
w_ideal = -0.5*(c1t-c2t)
x_ideal = -0.5*(b1t-b2t)
print('%-6s %10s %10s %10s %8s' % ('param','rms_applied','rms_ideal','corr','ratio'))
for nm,a,b in (('u',u_true,u_ideal),('v',v_true,v_ideal),('w',w_true,w_ideal),('x',x_true,x_ideal)):
    a=np.asarray(a); b=np.asarray(b)
    print('%-6s %10.3e %10.3e %10.3f %8.2f' % (nm, a.std(), b.std(), np.corrcoef(a,b)[0,1], (a.std()/b.std() if b.std()>0 else np.nan)))
sa1,_,sc1=core_scales(enc, reco['pt1'], reco['eta1'], reco['q1'])
sa2,_,sc2=core_scales(enc, reco['pt2'], reco['eta2'], reco['q2'])
print()
print('prior sigma_a1 median %.4f%%  sigma_phi1 median %.2e' % (100*np.median(sa1), np.median(sc1)))
print('TRUE residual a1 rms %.4f%%   -> sigma_a under-estimated by %.2fx' % (100*a1t.std(), a1t.std()/np.median(sa1)))
print('TRUE residual c1 rms %.2e   -> sigma_phi under-estimated by %.2fx' % (c1t.std(), c1t.std()/np.median(sc1)))
