import sys, json; sys.path.insert(0,'code')
import numpy as np
from otus_core import RESONANCES
from ml.spectra_closure import load_window
from ml.shape_objective import ETA_EDGES, PT_EDGES

anc=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json'))
print("model inputs are (log pT, eta, q) -- the MASS never enters the network.")
print("so 'narrow mass range' matters only through KINEMATIC coverage.\n")
print(f"{'region':8s} {'N pairs':>10s} {'mu pT 16%':>10s} {'50%':>8s} {'84%':>8s}")
stats={}
for reg in ('jpsi','psi2s','ups1s','z'):
    sig=anc['regions'][reg]['inclusive']['fit']['sigma']
    m0=RESONANCES[reg].mass
    d=load_window(m0-3*sig, m0+3*sig, cap=1_500_000)
    mu=np.concatenate([d['pt1'],d['pt2']])
    q=np.percentile(mu,[16,50,84])
    stats[reg]={'n':int(d['pt1'].size),'p16':float(q[0]),'p50':float(q[1]),'p84':float(q[2])}
    print(f"{reg:8s} {d['pt1'].size:10d} {q[0]:10.2f} {q[1]:8.2f} {q[2]:8.2f}")

print("\nPT_EDGES used for the anchor cells:", list(PT_EDGES))
print("the Z's anchor cells are all in the LAST pT bin (40-200 GeV).")
print("\nHow much J/psi-anchored data lies in that cell?")
for reg in ('jpsi','ups1s','z'):
    sig=anc['regions'][reg]['inclusive']['fit']['sigma']
    m0=RESONANCES[reg].mass
    d=load_window(m0-3*sig, m0+3*sig, cap=1_500_000)
    mu=np.concatenate([d['pt1'],d['pt2']])
    frac=(mu>40).mean()
    print(f"  {reg:8s}: fraction of muons with pT>40 GeV = {frac*100:6.2f}%  "
          f"(~{(mu>40).sum():,} muons)")
