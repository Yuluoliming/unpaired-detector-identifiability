import sys, numpy as np
sys.path.insert(0, 'C:/Users/AhrixMarin/Desktop/otus_program/src')
from otus_fastsim.anchors import fit as af
sys.stdout.reconfigure(encoding='utf-8')
def toy(amp, bkg, seed, mu=91.19, sigma=1.2, decay=100.0):
    lo, hi, width = af.WINDOWS['z']
    x = af.bin_centers(lo, hi, width)
    x0 = float(np.mean(x))
    v = af.VoigtFixedWidth(0.5*af.NATURAL_WIDTH['z'])
    model = amp*v(x, mu, sigma) + af.ExponentialBackground(x0)(x, bkg, decay)
    return np.random.default_rng(seed).poisson(model).astype(np.float64)
kw = dict(background='exponential', sigma0=1.0)
rows=[]
for seed in range(20261109, 20261129):
    c = toy(322.0,4.6,seed)
    p = af.fit_poisson_data(c,'z',**kw)
    q = af.fit_weighted_sim(c,c,'z',**kw)
    e = [float(np.hypot(p.errors[i],q.errors[i])) for i in (1,2)]
    dmu = abs(p.params[1]-q.params[1])/e[0]
    dsg = abs(p.params[2]-q.params[2])/e[1]
    rows.append((seed,int(c.sum()),p.converged,q.converged,dmu,dsg,q.params[2],p.params[2],p.chi2_ndf,q.chi2_ndf))
for r in rows: print(r[0],r[1],r[2],r[3],f'{r[4]:.3f}',f'{r[5]:.3f}',f'{r[6]:.4f}',f'{r[7]:.4f}',f'{r[8]:.2f}',f'{r[9]:.2f}')
d=np.array([[r[4],r[5]] for r in rows])
print('mean',d.mean(axis=0),'median',np.median(d,axis=0),'max',d.max(axis=0))