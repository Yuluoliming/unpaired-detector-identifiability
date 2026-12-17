import numpy as np, sys
sys.stdout.reconfigure(encoding='utf-8')
from otus_fastsim.truth.fsr_kernel import FsrKernel
out={}
for state in ('jpsi','psi2s','ups1s'):
    k=FsrKernel.load('D:/otus_program_data/otus_fastsim/priors/fsr_v2/fsr_kernel_v1.npz', state=state, variant='nominal')
    X=[]; W=[]; per=[]
    for b,d in enumerate(k.bins):
        x=np.concatenate([d['x1'],d['x2']]); w=np.concatenate([d['weight'],d['weight']])
        X.append(x); W.append(w)
        idx=np.argsort(x); xs=x[idx]; cw=np.cumsum(w[idx]); cw/=cw[-1]
        per.append(float(np.interp(0.05,cw,xs)))
    x=np.concatenate(X); w=np.concatenate(W)
    idx=np.argsort(x); xs=x[idx]; cw=np.cumsum(w[idx]); cw/=cw[-1]
    out[state]={'pooled_p5':float(np.interp(0.05,cw,xs)),'per_bin_p5':per,'n':int(x.size),'sumw':float(w.sum())}
    print(state, out[state])
import json; json.dump(out,open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/kernel_pooled_p5.json','w'),indent=2)