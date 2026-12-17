import numpy as np
from otus_fastsim.anchors import cells as grid, fit as af
d = np.load(r'D:\otus_program_data\otus_fastsim\anchors\data_hist_v2.npz')
lo, hi, width = af.WINDOWS['z']
x = af.bin_centers(lo, hi, width)
shape = af.VoigtFixedWidth(0.5 * af.NATURAL_WIDTH['z'])
for label in ['e0_p4', 'e1_p4', 'e2_p3']:
    e, p = label.split('_'); c = grid.cell_index(int(e[1:]), int(p[1:]))
    counts = d['hist_z'][c]
    x0 = 90.0
    bkg = af.ExponentialBackground(x0)
    def model(par):
        A, mu, sig, b0, L = par
        return A * shape(x, mu, sig) + bkg(x, b0, L)
    def obj(par):
        return af.poisson_deviance(counts, np.maximum(model(par), 1e-12))
    for start in ([3500, 91.0, 1.5, 50.0, 100.0],
                  [2000, 91.0, 1.0, 100.0, 50.0],
                  [5000, 90.0, 2.0, 30.0, 200.0]):
        r = af._minimise(obj, start, [(0, np.inf), (70, 110), (0.02, 5.0), (0, np.inf), (0.1, 400.0)], 30000)
        p = r.x
        chi2 = float(np.sum((counts - np.maximum(model(p), 1e-12))**2 / np.maximum(model(p), 1e-12)))
        print(label, 'start', start[2:4], '-> dev=%.1f chi2=%.1f mu=%.2f sig=%.2f b0=%.1f L=%.0f ok=%s' % (r.fun, chi2, p[1], p[2], p[3], p[4], r.success))
