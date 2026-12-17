import numpy as np, os, sys
sys.path.insert(0, os.path.join(r'C:\Users\AhrixMarin\Desktop\otus_fastsim','repo','src'))
from otus_fastsim.anchors import cells as cg, fit as af
d = np.load(os.path.join(r'C:\Users\AhrixMarin\Desktop\otus_fastsim','work','anchors','data_hist_v2.npz'))
h = d['hist_ups']
lo,hi,wd = af.WINDOWS['ups']; xs = af.bin_centers(lo,hi,wd); x0=float(np.mean(xs))
m1,m2,m3 = af.MASSES['ups1s'], af.MASSES['ups2s'], af.MASSES['ups3s']
shift=(0.0,m2-m1,m3-m1); ratio=(1.0,m2/m1,m3/m1)
cbs=[af.CrystalBall(1.38183,29.8538,m) for m in (m1,m2,m3)]; bkg=af.QuadraticBackground(x0)
def model(p):
    out=bkg(xs,p[5],p[6],p[7])
    for k,cb in enumerate(cbs): out=out+p[k]*cb(xs,p[3]+shift[k],p[4]*ratio[k])
    return out
def dev(p, ys):
    return af.poisson_deviance(ys, np.maximum(model(p),1e-12))
for ieta in range(4):
  for ipt in (1,):
    ys = h[cg.cell_index(ieta, ipt)]
    r0 = af.fit_upsilon_joint(ys, alpha=1.38183, n=29.8538)
    t0 = dv0 = dev(r0.params, ys)
    line = 'e%d_p%d n=%6.0f single: sig=%8.3f mu=%9.3f dev=%.4g |' % (ieta, ipt, ys.sum(), r0.params[4], r0.params[3], t0)
    for s in (0.05, 0.09, 0.15, 0.30):
        r = af.fit_upsilon_joint(ys, alpha=1.38183, n=29.8538, sigma_bounds=(s, s*(1+1e-9)))
        line += ' s%.2f:dev=%.3g(sig=%.3f,mu=%.1f)' % (s, dev(r.params,ys), r.params[4], r.params[3])
    print(line, flush=True)