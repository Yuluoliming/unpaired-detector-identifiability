import sys; sys.path.insert(0,'code')
import numpy as np, torch
from ml.fastsim import FastSimulator
sim=FastSimulator('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v5_jpsiz.pt', device='cpu', seed=2024)
m=sim.model
n=400000
rng=np.random.default_rng(0)
pt=rng.uniform(3,15,n); eta=rng.uniform(-2,2,n); q=rng.choice([-1.,1.],n)
lp=torch.log(torch.as_tensor(pt,dtype=torch.float32))
et=torch.as_tensor(eta,dtype=torch.float32); qq=torch.as_tensor(q,dtype=torch.float32)
g=torch.Generator().manual_seed(123)
with torch.no_grad():
    ab, comp = m.sample(lp, et, qq, generator=g)
    core = m.core_sigma(lp, et, qq).numpy()
    w, mu, L = m.params(lp, et, qq)
    wlin = torch.exp(w).numpy()
ab=ab.numpy()
print('%-4s %12s %12s %12s %10s' % ('dim','sampled rms','core_sigma','full-sd(std)','ratio'))
for d,name in enumerate(('a (dpT/pT)','b (deta)','c (dphi)')):
    print('%-4s %12.4e %12.4e %12.4e %10.2f' % (name, ab[:,d].std(), np.median(core[:,d]), ab[:,d].std()/np.median(core[:,d]), 0))
print()
print('mixture weights: core mean %.4f  tail mean %.4f' % (wlin[:,0].mean(), wlin[:,1].mean()))
# full model sd: per-component sigma_k = core*r_k, so total var = sum_k w_k (mu_k^2 + sigma_k^2) - mean^2
r=np.array([1.0,1.5])
for d,name in enumerate(('a','b','c')):
    var=0.0
    for k in range(2):
        sd_k = core[:,d]*r[k]
        var = var + wlin[:,k]*(mu[:,k,d].numpy()**2 + sd_k**2)
    mean = (wlin*mu[:,:,d].numpy()).sum(axis=1)
    tot = np.sqrt(var-mean**2)
    print('  dim %s: analytic total sd %.4e   vs sampled %.4e  ratio %.2f' % (name, np.median(tot), ab[:,d].std(), ab[:,d].std()/np.median(tot)))
