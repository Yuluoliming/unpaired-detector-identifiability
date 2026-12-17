import sys; sys.path.insert(0,'code')
import numpy as np, torch
from ml.fastsim import FastSimulator
rng=np.random.default_rng(0); n=200000
pt=rng.uniform(3,15,n); eta=rng.uniform(-2,2,n); q=rng.choice([-1.,1.],n)
for tag in ('neural_response_v5_jpsiz','neural_response_v7'):
    sim=FastSimulator(f'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/{tag}.pt', device='cpu', seed=2024)
    m=sim.model
    with torch.no_grad():
        lp=torch.log(torch.as_tensor(pt,dtype=torch.float32))
        et=torch.as_tensor(eta,dtype=torch.float32); qq=torch.as_tensor(q,dtype=torch.float32)
        w,mu,L=m.params(lp,et,qq)
        wl=torch.exp(w).numpy()
        cap=float(m.f_tail_max)
        ladder=[float(x) for x in m.scale_ladder]
    print('%-28s  cap f_tail_max=%.2f   actual mean f_tail=%.4f  (min %.4f max %.4f)  ladder=%s'
          % (tag, cap, 1-wl[:,0].mean(), 1-wl[:,0].max(), 1-wl[:,0].min(), ladder))
