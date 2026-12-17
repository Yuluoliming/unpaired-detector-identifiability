import numpy as np
from scipy import optimize, special
from otus_fastsim.anchors import cells as grid, fit as af
d = np.load(r'D:\otus_program_data\otus_fastsim\anchors\data_hist_v2.npz')
lo, hi, width = af.WINDOWS['z']
x = af.bin_centers(lo, hi, width)
def voigt(x, mu, sigma, gamma):
    core = special.voigt_profile(x - mu, sigma, gamma)
    peak = special.voigt_profile(0.0, sigma, gamma)
    return core / peak
for label in ['e0_p4', 'e1_p4']:
    e, p = label.split('_'); c = grid.cell_index(int(e[1:]), int(p[1:]))
    counts = d['hist_z'][c]
    x0 = 90.0
    cases = {
        'vexp_fixedgam': (5, lambda q: q[0]*voigt(x, q[1], q[2], 1.2476) + q[3]*np.exp(-(x-x0)/np.maximum(q[4],1e-6)),
                          [3000, 91, 1.5, 50, 100], [(0,np.inf),(70,110),(0.02,5),(0,np.inf),(0.1,400)]),
        'vexp_freegam': (6, lambda q: q[0]*voigt(x, q[1], q[2], q[5]) + q[3]*np.exp(-(x-x0)/np.maximum(q[4],1e-6)),
                         [3000, 91, 1.0, 50, 100, 1.0], [(0,np.inf),(70,110),(0.02,5),(0,np.inf),(0.1,400),(0.001,20)]),
        'vquad_fixedgam': (6, lambda q: q[0]*voigt(x, q[1], q[2], 1.2476) + q[3] + q[4]*(x-x0) + q[5]*(x-x0)**2,
                           [3000, 91, 1.5, 100, 0, 0], [(0,np.inf),(70,110),(0.02,5),(0,np.inf),(-np.inf,np.inf),(-np.inf,np.inf)]),
        'vquad_freegam': (7, lambda q: q[0]*voigt(x, q[1], q[2], q[6]) + q[3] + q[4]*(x-x0) + q[5]*(x-x0)**2,
                          [3000, 91, 1.0, 100, 0, 0, 1.0], [(0,np.inf),(70,110),(0.02,5),(0,np.inf),(-np.inf,np.inf),(-np.inf,np.inf),(0.001,20)]),
    }
    for name, (npar, model, p0, bnds) in cases.items():
        def obj(q):
            return af.poisson_deviance(counts, np.maximum(model(q), 1e-12))
        r = optimize.minimize(obj, np.array(p0, float), method='L-BFGS-B', bounds=bnds, options={'maxiter': 40000, 'maxfun': 200000})
        mm = np.maximum(model(r.x), 1e-12)
        chi2 = float(np.sum((counts - mm)**2 / mm))
        print('%s %-14s chi2/ndf=%.3f  mu=%.2f sig=%.2f gam=%.3f ok=%s' % (label, name, chi2/(counts.size-npar), r.x[1], r.x[2], (r.x[5] if npar==6 and name=='vexp_freegam' else r.x[-1] if name=='vquad_freegam' else 1.2476), r.success))
