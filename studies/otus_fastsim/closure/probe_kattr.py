import numpy as np, json
sys_path=None
from otus_fastsim.truth.fsr_kernel import FsrKernel
out={}
for state in ('jpsi','psi2s','ups1s'):
    k=FsrKernel.load('D:/otus_program_data/otus_fastsim/priors/fsr_v2/fsr_kernel_v1.npz', state=state, variant='nominal')
    xs=[]; ws=[]
    for b in range(3):
        e=k.entries(b) if hasattr(k,'entries') else None
        xs.append(None)
    print(state, 'bins', getattr(k,'bins',None), 'attrs', [a for a in dir(k) if not a.startswith('_')][:20])