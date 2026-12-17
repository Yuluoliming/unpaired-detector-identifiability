import json, numpy as np
from otus_fastsim.anchors import cells as grid, fit as af
d = np.load(r'D:\otus_program_data\otus_fastsim\anchors\data_hist_v2.npz')
res = json.load(open(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a\U4_anchor_fits.json'))
lo, hi, width = af.WINDOWS['z']
x = af.bin_centers(lo, hi, width)
for label in ['e0_p4', 'e1_p4', 'e1_p3', 'e3_p3']:
    e, p = label.split('_')
    c = grid.cell_index(int(e[1:]), int(p[1:]))
    counts = d['hist_z'][c]
    cell = res['cells'][label]
    pr = cell['nominal']['params']; extra = cell['nominal']['extra']
    mu, sig = pr['mu'], pr['sigma']; b0, L = pr['b0'], pr['b1']
    # reconstruct: quadratic? no, exponential with x0 = mean of fit window
    f_lo, f_hi = 74.0, 106.0
    use = (x >= f_lo) & (x <= f_hi)
    x0 = float(np.mean(x[use]))
    shape = af.VoigtFixedWidth(0.5 * af.NATURAL_WIDTH['z'])
    model = pr['A'] * shape(x, mu, sig) + b0 * np.exp(-(x - x0) / L)
    # coarse pulls in 1 GeV bins
    edges = np.arange(70.0, 110.01, 1.0)
    print('===', label, 'mu=%.1f sig=%.1f b0=%.1f L=%.1f chi2/ndf=%.2f' % (mu, sig, b0, L, cell['nominal']['chi2_ndf']))
    for a, b in zip(edges[:-1], edges[1:]):
        m = (x >= a) & (x < b)
        y = counts[m].sum(); mm = model[m].sum()
        s = np.sqrt(max(mm, 1.0))
        print('  %5.1f-%5.1f  y=%9.0f  model=%9.1f  pull=%+6.1f' % (a, b, y, mm, (y - mm) / s))
