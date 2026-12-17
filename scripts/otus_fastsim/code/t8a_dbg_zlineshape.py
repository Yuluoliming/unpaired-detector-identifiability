# -*- coding: utf-8 -*-
"""Diagnostic: E-chain truth mass line shape vs O gen mass (not a pre-registered step)."""
import numpy as np
from otus_fastsim.anchors import cells as cg
from otus_fastsim.closure.embedchain import embed_pairs
from otus_fastsim.closure.chains import mass_from_kin, window_edges
from otus_fastsim.truth.fsr_kernel import FsrKernel
from otus_fastsim.truth.rebuild import mass_of

p = np.load('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/cz_pseudo_val.npz')
pt1,eta1,phi1 = p['reco_pt1'],p['reco_eta1'],p['reco_phi1']
pt2,eta2,phi2 = p['reco_pt2'],p['reco_eta2'],p['reco_phi2']
q1 = p['reco_q1'].astype(float); q2 = p['reco_q2'].astype(float)
m0tab = np.load('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/z_mass_table_v1.npz')['onia_m']
m0tab = np.sort(m0tab)
def sampler(rng,n): return np.interp(rng.random(n), np.linspace(0,1,m0tab.size), m0tab)
sigma = {cg.cell_index(i,j): 1.30 for i,j in cg.cells_for('z')}
# same seed sequence as the E driver: embed uses SEED_KERNEL, kernel draws SEED_KERNEL_DRAW
s = embed_pairs(pt1,eta1,phi1,q1,pt2,eta2,phi2,q2, region='z', sigma_by_cell=sigma,
                rng=np.random.default_rng(20261107), fsr=None, variant='nominal',
                mass=None, mass_sampler=sampler)
k = FsrKernel.load('D:/otus_program_data/otus_fastsim/priors/fsr_v2/fsr_kernel_v1.npz', state='z', variant='nominal')
rng = np.random.default_rng(20261107)
v1 = np.stack([s.truth_pt1*0+0, s.truth_pt1*0, s.truth_pt1*0, s.truth_pt1*0],1)  # placeholder
from otus_fastsim.truth.rebuild import muons_from_kinematics, kin_from_muons
def fa(pt,eta,phi):
    mu = muons_from_kinematics(pt,eta,phi)
    return np.stack([mu['e'],mu['px'],mu['py'],mu['pz']],1)
A1 = fa(s.truth_pt1,s.truth_eta1,s.truth_phi1); A2 = fa(s.truth_pt2,s.truth_eta2,s.truth_phi2)
ent = k.sample(np.asarray(s.onia_pt,float), rng=rng)
O1,O2 = k.apply_entries(A1,A2,ent)
mt = mass_of({'px':O1[:,1]+O2[:,1],'py':O1[:,2]+O2[:,2],'pz':O1[:,3]+O2[:,3],'e':O1[:,0]+O2[:,0]})
# mass before kernel (should equal sampled m0)
mb = mass_of({'px':A1[:,1]+A2[:,1],'py':A1[:,2]+A2[:,2],'pz':A1[:,3]+A2[:,3],'e':A1[:,0]+A2[:,0]})
mg = mass_from_kin(p['gen_pt1'],p['gen_eta1'],p['gen_phi1'],p['gen_pt2'],p['gen_eta2'],p['gen_phi2'])
def s68(x):
    q=np.quantile(x,[0.16,0.5,0.84]); return q[1],0.5*(q[2]-q[0])
def rep(nm,x):
    for lo,hi in [(70,110),(81,101)]:
        y=x[(x>=lo)&(x<hi)]
        m,s=s68(y); print('%-22s [%d,%d) n=%d med=%.4f s68=%.4f var=%.3f'%(nm,lo,hi,y.size,m,s,np.var(y)))
rep('E m_before_kernel',mb); rep('E m_after_kernel',mt); rep('O gen mass',mg)
print('mean shift kernel: ', np.mean(mb-mt), 'frac x<1:', np.mean(mt<mb))
print('kernel mean x1 %.6f x2 %.6f'%(ent[:,0].mean(), ent[:,3].mean()))
