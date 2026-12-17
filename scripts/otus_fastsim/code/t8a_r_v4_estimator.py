import sys, json, time
sys.path.insert(0, 'src')
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
from otus_fastsim.anchors import fit as af
from otus_fastsim.anchors.cells import cells_for, cell_index

T0 = time.time()
CELLS_Z = [cell_index(i, j) for i, j in cells_for('z')]
CELLS_ONIA = [cell_index(i, j) for i, j in cells_for('onia')]
NB = {'z': 2000, 'ups': 2500}
ALPHA_UPS = 1.3818328211835402
N_UPS = 29.853843142828072

def load_chain(path, region):
    d = np.load(path)
    return (d[region + '__global_bin'], d[region + '__weight']) if region + '__global_bin' in d else (d['global_bin'], d['weight'])

def hist(gb, w, cells, nb, lo=0, hi=None):
    cell = gb // nb; b = gb % nb
    mask = np.isin(cell, cells)
    b = b[mask]; ww = w[mask]
    h = np.bincount(b, weights=ww, minlength=nb)
    h2 = np.bincount(b, weights=ww**2, minlength=nb)
    hi = nb if hi is None else hi
    return h[lo:hi], h2[lo:hi], int(mask.sum())

def fit_hist(h, h2, region, statistic):
    if region == 'ups1s':
        return af.multi_start(af.fit_weighted_sim, h, h2, region,
                             background='quadratic', alpha=ALPHA_UPS, n=N_UPS,
                             statistic=statistic)
    return af.multi_start(af.fit_weighted_sim, h, h2, region,
                          background='exponential', statistic=statistic,
                          sigma0s=(0.5, 1.0, 2.0, 3.0))

def summary(res):
    out = {'params': [float(v) for v in res.params],
           'errors': [float(v) for v in res.errors],
           'chi2': float(res.chi2), 'ndf': int(res.ndf),
           'objective': float(res.objective),
           'converged': bool(res.converged),
           'at_bound': {k: bool(v) for k, v in res.at_bound.items()},
           'statistic': res.extra.get('statistic'),
           'objective_kind': res.extra.get('objective'),
           'n_bins': int(res.extra.get('n_bins', 0))}
    return out

def z_toy(amp, bkg, seed):
    lo, hi, width = af.WINDOWS['z']
    x = af.bin_centers(lo, hi, width); x0 = float(np.mean(x))
    v = af.VoigtFixedWidth(0.5 * af.NATURAL_WIDTH['z'])
    model = amp * v(x, 91.19, 1.2) + af.ExponentialBackground(x0)(x, bkg, 100.0)
    return np.random.default_rng(seed).poisson(model).astype(np.float64)

def unit_block():
    kw = dict(background='exponential', sigma0=1.0)
    counts = z_toy(322.0, 4.6, 20261108)
    p = af.fit_poisson_data(counts, 'z', **kw)
    q = af.fit_weighted_sim(counts, counts, 'z', **kw)
    d = [(q.params[i] - p.params[i]) / float(np.hypot(p.errors[i], q.errors[i])) for i in (1, 2)]
    scatter = []
    for s in (20261108, 20261109, 20261110, 20261111, 20261112):
        c = z_toy(322.0, 4.6, s)
        pp = af.fit_poisson_data(c, 'z', **kw)
        qq = af.fit_weighted_sim(c, c, 'z', **kw)
        scatter.append([(qq.params[1] - pp.params[1]) / float(np.hypot(pp.errors[1], qq.errors[1])),
                        (qq.params[2] - pp.params[2]) / float(np.hypot(pp.errors[2], qq.errors[2]))])
    arr = np.asarray(scatter)
    rc = z_toy(32.2, 0.46, 20261108)
    pear = af.fit_weighted_sim(rc, rc, 'z', **kw)
    ney = af.fit_weighted_sim(rc, rc, 'z', **kw, statistic='neyman')
    return {'toy': {'region': 'z', 'model': 'Voigt(gamma=1.2476)+exponential', 'sigma_true': 1.2,
                    'counts_1e5': int(counts.sum()), 'seed': 20261108},
            'high_count': {'dmu_over_sigma': d[0], 'dsigma_over_sigma': d[1],
                           'threshold': 0.1, 'passed': bool(abs(d[0]) < 0.1 and abs(d[1]) < 0.1)},
            'seed_scatter': {'seeds': [20261108, 20261109, 20261110, 20261111, 20261112],
                             'dmu_over_sigma': [float(v) for v in arr[:, 0]],
                             'dsigma_over_sigma': [float(v) for v in arr[:, 1]],
                             'mean_dsigma': float(arr[:, 1].mean()),
                             'sd_dsigma': float(arr[:, 1].std(ddof=1))},
            'low_count': {'counts': int(rc.sum()),
                          'pearson_sigma': float(pear.params[2]),
                          'neyman_sigma': float(ney.params[2]), 'sigma_true': 1.2}}

def compare_chain(o_path, e_path, region, cells, nb, lo=0, hi=None):
    out = {}
    for tag, path in (('O', o_path), ('E', e_path)):
        gb, w = load_chain(path, region)
        h, h2, n = hist(gb, w, cells, nb, lo, hi)
        out[tag] = {'n_entries': n, 'sum_w': float(h.sum()), 'sum_w2': float(h2.sum())}
        fit_region = 'ups1s' if region == 'ups' else region
        for stat in ('pearson', 'neyman'):
            r = fit_hist(h, h2, fit_region, stat)
            out[tag][stat] = summary(r)
    rel = {}
    for stat in ('pearson', 'neyman'):
        o, e = out['O'][stat], out['E'][stat]
        i_mu, i_sig = (1, 2) if region == 'z' else (1, 2)
        rel[stat] = {'rel_mu_pct': 100.0 * (e['params'][i_mu] / o['params'][i_mu] - 1.0),
                     'rel_sigma_pct': 100.0 * (e['params'][i_sig] / o['params'][i_sig] - 1.0)}
    out['rel'] = rel
    return out

cmp = {}
cmp['cz'] = compare_chain('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_o_cz.npz',
                          'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_e_z_nominal_nominal_nominal.npz',
                          'z', CELLS_Z, NB['z'])
cmp['conia_ups1s'] = compare_chain('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_o_conia_ups1s.npz',
                                   'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_e_ups1s_nominal_nominal_nominal.npz',
                                   'ups', CELLS_ONIA, NB['ups'], lo=600, hi=1360)

doc = {'task': 'T8a-r V4 estimator: Pearson simulation statistic',
       'model': 'sim variance r*mu_i(theta); r = sum(w^2)/sum(w) per histogram',
       'legacy': 'neyman (observed sum(w^2)_i variance)',
       'unit_test': unit_block(),
       'comparison': cmp,
       'ups_single_cb': {'alpha': ALPHA_UPS, 'n': N_UPS,
                         'alpha_n_source': 'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_shape_ups1s.json'},
       'wall_s': float(time.time() - T0)}
with open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V4_estimator.json', 'w') as f:
    json.dump(doc, f, indent=2)
print(json.dumps({'unit': doc['unit_test']['high_count'],
                  'low': doc['unit_test']['low_count'],
                  'scatter': doc['unit_test']['seed_scatter'],
                  'rel_cz': cmp['cz']['rel'], 'rel_ups': cmp['conia_ups1s']['rel'],
                  'wall_s': doc['wall_s']}, indent=2))