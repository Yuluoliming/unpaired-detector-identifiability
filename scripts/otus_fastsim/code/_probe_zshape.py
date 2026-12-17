import json, numpy as np
d = np.load(r"D:\otus_program_data\otus_fastsim\anchors\data_hist_v2.npz")
res = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a\U4_anchor_fits.json"))
from otus_fastsim.anchors import cells as grid, fit as af
lo, hi, width = af.WINDOWS['z']
x = af.bin_centers(lo, hi, width)
shape = af.VoigtFixedWidth(0.5 * af.NATURAL_WIDTH['z'])
for label in ['e0_p4', 'e1_p4']:
    e, p = label.split('_'); c = grid.cell_index(int(e[1:]), int(p[1:]))
    counts = d['hist_z'][c]
    cell = res['cells'][label]; pr = cell['nominal']['params']
    print('===', label, 'n=%.0f' % counts.sum(), {k: round(v, 4) for k, v in pr.items()},
          'chi2/ndf=%.2f ndf=%d' % (cell['nominal']['chi2_ndf'], cell['nominal']['ndf']))
    f_lo, f_hi = 74.0, 106.0
    use = (x >= f_lo) & (x <= f_hi); x0 = float(np.mean(x[use]))
    model = pr['A'] * shape(x, pr['mu'], pr['sigma']) + pr['b0'] * np.exp(-(x - x0) / pr['b1'])
    edges = np.arange(70.0, 110.01, 2.0)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (x >= a) & (x < b)
        y = counts[m].sum(); mm = model[m].sum()
        print('  %5.1f-%5.1f y=%9.0f model=%9.1f ratio=%.3f' % (a, b, y, mm, y / max(mm, 1)))
# data mass consistency check on one shard
with np.load(r'D:\otus_program_data\dimuon_anchor\datasets\dimuon_pairs_v1\part-0000.npz') as z:
    pt1, eta1, phi1 = z['pt1'][:200000].astype(float), z['eta1'][:200000].astype(float), z['phi1'][:200000].astype(float)
    pt2, eta2, phi2 = z['pt2'][:200000].astype(float), z['eta2'][:200000].astype(float), z['phi2'][:200000].astype(float)
    mstored = z['m'][:200000]
r = np.minimum(0.05, 1.0)
def four(pt, eta, phi, mass=0.1056583755):
    px = pt*np.cos(phi); py = pt*np.sin(phi); pz = pt*np.sinh(eta)
    e = np.sqrt(px*px + py*py + pz*pz + mass*mass)
    return np.stack([e, px, py, pz], axis=-1)
mu1 = four(pt1, eta1, phi1); mu2 = four(pt2, eta2, phi2)
M = (mu1 + mu2)
mm = np.sqrt(np.maximum(M[:,0]**2 - M[:,1]**2 - M[:,2]**2 - M[:,3]**2, 0))
print('mass check: max|recomputed - stored| = %.3e, median %.4f' % (np.max(np.abs(mm - mstored)), np.median(mm)))
