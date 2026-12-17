import sys, json; sys.path.insert(0,'code')
import numpy as np
from otus_core import RESONANCES
from ml.spectra_closure import load_window
from ml.zprior import load as zload
anc=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json'))
print('%-7s %14s %14s %10s' % ('region','prior med pt','data med pt','ratio'))
rows={}
for r in ('jpsi','psi2s','ups1s','z'):
    zp=zload(r)
    if zp is None: continue
    sig=anc['regions'][r]['inclusive']['fit']['sigma']
    m0=RESONANCES[r].mass
    d=load_window(m0-6*sig, m0+6*sig)
    mp=float(np.median(zp['pt'])); md=float(np.median(d['pt']))
    rows[r]={'prior_med_pt':mp,'data_med_pt':md,'ratio':md/mp}
    print('%-7s %14.2f %14.2f %10.2f' % (r,mp,md,md/mp))
json.dump(rows, open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/prior_kinematic_mismatch.json','w'), indent=1)
print('\nwrote results/ml/prior_kinematic_mismatch.json')
