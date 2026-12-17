# -*- coding: utf-8 -*-
"""V5.3 gen-level FSR-model comparison (C-Z pseudo data event set).

G1 : 12353 gen muon-pair mass (CMS full-simulation FSR) for the same events that
     generated the C-Z pseudo data.
G2 : donor kinematics + fsr_v2 Z pre-radiation line shape + nominal FSR kernel
     (= the truth that enters B0 in the C-Z E chain); N_REP kernel redraws per pair,
     each with weight weight/N_REP, exactly as the E chain oversampling does.
G3 : same as G2 but without the kernel (pre-radiation line shape only).

All shape comparisons use the same grid and the same Z estimator (V4: Poisson for
the unweighted G1 counts, Pearson for the weighted G2/G3 histograms).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from otus_fastsim.anchors import fit
from otus_fastsim.closure.embedchain import embed_pairs
from otus_fastsim.truth.fsr_kernel import FsrKernel
from otus_fastsim.truth.rebuild import mass_of, muons_from_kinematics, rebuild_at_mass_4vec

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
SEED_EMBED = 20261107
SEED_KERNEL_DRAW = 20261107
N_REP = 50
GRID_LO, GRID_HI, GRID_BW = 40.0, 160.0, 0.02
FOUR = ('px', 'py', 'pz', 'e')


def sigma_table(path, region_key):
    with open(path, 'r', encoding='utf-8') as fh:
        payload = json.load(fh)
    nested = payload.get('cells')
    cells = {}

    def records(obj):
        if not isinstance(obj, dict):
            return {}
        return {k: v for k, v in obj.items() if isinstance(v, dict) and 'nominal' in v}

    if isinstance(nested, dict):
        cells = records(nested.get(region_key))
        if not cells:
            cells = records(nested)
    if not cells:
        cells = records(payload.get(region_key))
    if not cells:
        raise KeyError('no cell table %r in %s' % (region_key, path))
    out = {}
    for label, info in cells.items():
        if 'ieta' in info and 'ipt' in info:
            ieta, ipt = int(info['ieta']), int(info['ipt'])
        else:
            head, tail = str(label).split('_p')
            ieta, ipt = int(head.lstrip('e')), int(tail)
        params = info['nominal']['params']
        sigma = float(params['sigma'] if isinstance(params, dict) else params[2])
        out[ieta * 5 + ipt] = sigma
    return out


def mass_sampler_from_table(path, lo=50.0, hi=150.0):
    z = np.load(path)
    m = np.sort(z['onia_m'].astype(np.float64))
    m = m[(m >= lo) & (m <= hi)]
    if m.size < 1000:
        raise ValueError('mass table has only %d entries' % m.size)

    def sampler(rng, n):
        u = rng.random(n)
        return np.interp(u, np.linspace(0.0, 1.0, m.size), m)

    sampler.table = m
    return sampler


def hist(values, weights, lo=GRID_LO, hi=GRID_HI, bw=GRID_BW):
    edges = np.arange(lo, hi + 0.5 * bw, bw)
    idx = np.floor((np.asarray(values) - lo) / bw).astype(np.int64)
    w = np.asarray(weights, dtype=np.float64)
    ok = (idx >= 0) & (idx < edges.size - 1)
    h = np.bincount(idx[ok], weights=w[ok], minlength=edges.size - 1)
    return h.astype(np.float64), edges


def quantiles(h, edges, qs):
    c = np.cumsum(h)
    c = c / c[-1]
    centers = 0.5 * (edges[:-1] + edges[1:])
    return [float(v) for v in np.interp(np.asarray(qs), c, centers)]


def ks_binned(h1, h2):
    c1 = np.cumsum(h1)
    c1 = c1 / c1[-1]
    c2 = np.cumsum(h2)
    c2 = c2 / c2[-1]
    return float(np.max(np.abs(c1 - c2)))


def window_slice(h, edges):
    lo, hi, bw = fit.WINDOWS['z']
    i0 = int(round((lo - GRID_LO) / GRID_BW))
    n = int(round((hi - lo) / bw))
    sub = h[i0:i0 + n]
    if sub.size != n:
        raise ValueError('window slice mismatch: %d vs %d' % (sub.size, n))
    return sub


def briefly(res):
    d = res.as_dict()
    return {
        'kind': d['kind'],
        'statistic': d['extra'].get('statistic'),
        'params': d['params'],
        'errors': d['errors'],
        'chi2_ndf': d['chi2_ndf'],
        'objective': d['objective'],
        'converged': d['converged'],
        'at_bound': d['at_bound'],
        'yields': d['yields'],
        'extra': {k: v for k, v in d['extra'].items() if k != 'sigma0_starts'},
    }


def stats(h, edges, label, fit_result):
    q = quantiles(h, edges, [0.16, 0.5, 0.84])
    return {
        'label': label,
        'n_entries_in_grid': float(np.sum(h)),
        'median_GeV': q[1],
        'q16_GeV': q[0],
        'q84_GeV': q[2],
        'sigma68_GeV': 0.5 * (q[2] - q[0]),
        'fit': briefly(fit_result),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pseudo', default='C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/cz_pseudo_val.npz')
    ap.add_argument('--sigma-source', default='C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_anchor_fits.json')
    ap.add_argument('--mass-table', default='C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/z_mass_table_v1.npz')
    ap.add_argument('--kernel', default='D:/otus_program_data/otus_fastsim/priors/fsr_v2/fsr_kernel_v1.npz')
    ap.add_argument('--n-rep', type=int, default=N_REP)
    ap.add_argument('--out', default='C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V5_3_fsr_gen.json')
    args = ap.parse_args()
    t0 = time.time()

    d = np.load(os.path.join(PROJECT, args.pseudo))
    reco = dict(
        pt1=d['reco_pt1'], eta1=d['reco_eta1'], phi1=d['reco_phi1'], q1=d['reco_q1'],
        pt2=d['reco_pt2'], eta2=d['reco_eta2'], phi2=d['reco_phi2'], q2=d['reco_q2'],
    )
    gen = dict(
        pt1=d['gen_pt1'], eta1=d['gen_eta1'], phi1=d['gen_phi1'], q1=d['gen_q1'],
        pt2=d['gen_pt2'], eta2=d['gen_eta2'], phi2=d['gen_phi2'], q2=d['gen_q2'],
    )
    n_events = reco['pt1'].size

    sigma = sigma_table(os.path.join(PROJECT, args.sigma_source), 'z')
    sampler = mass_sampler_from_table(os.path.join(PROJECT, args.mass_table))
    kernel = FsrKernel.load(os.path.join(PROJECT, args.kernel), state='z', variant='nominal')

    rng_embed = np.random.default_rng(SEED_EMBED)
    t1 = time.time()
    sample = embed_pairs(
        reco['pt1'], reco['eta1'], reco['phi1'], reco['q1'],
        reco['pt2'], reco['eta2'], reco['phi2'], reco['q2'],
        region='z', sigma_by_cell=sigma, rng=rng_embed,
        mass=None, mass_sampler=sampler,
    )
    embed_s = time.time() - t1

    h_g3, edges = hist(sample.mass_truth, sample.weight)
    h_g3_w2, _ = hist(sample.mass_truth, np.square(sample.weight))
    h_g2 = np.zeros_like(h_g3)
    h_g2_w2 = np.zeros_like(h_g3)
    weights = sample.weight / float(args.n_rep)
    m0 = np.asarray(sample.mass_truth, dtype=np.float64)
    mu1d, mu2d = rebuild_at_mass_4vec(
        sample.truth_pt1, sample.truth_eta1, sample.truth_phi1,
        sample.truth_pt2, sample.truth_eta2, sample.truth_phi2, m0)
    mu1 = np.stack([mu1d['e'], mu1d['px'], mu1d['py'], mu1d['pz']], axis=-1)
    mu2 = np.stack([mu2d['e'], mu2d['px'], mu2d['py'], mu2d['pz']], axis=-1)
    rng_k = np.random.default_rng(SEED_KERNEL_DRAW)
    t2 = time.time()
    for _ in range(args.n_rep):
        entries = kernel.sample(sample.onia_pt, rng=rng_k)
        a1, a2 = kernel.apply_entries(mu1, mu2, entries)
        p_tot = a1[:, 1:4] + a2[:, 1:4]
        e_tot = a1[:, 0] + a2[:, 0]
        m = np.sqrt(np.maximum(e_tot * e_tot - np.sum(p_tot * p_tot, axis=1), 0.0))
        hh, _ = hist(m, weights, lo=GRID_LO, hi=GRID_HI, bw=GRID_BW)
        hh2, _ = hist(m, np.square(weights), lo=GRID_LO, hi=GRID_HI, bw=GRID_BW)
        h_g2 += hh
        h_g2_w2 += hh2
    kernel_s = time.time() - t2

    # G1: CMS full-simulation FSR, gen muons of the same pseudo-data events
    gmu1 = muons_from_kinematics(gen['pt1'], gen['eta1'], gen['phi1'])
    gmu2 = muons_from_kinematics(gen['pt2'], gen['eta2'], gen['phi2'])
    m_gen = np.asarray(mass_of({k: gmu1[k] + gmu2[k] for k in FOUR}), dtype=np.float64)
    h_g1_all, _ = hist(m_gen, np.ones_like(m_gen))
    sel = np.asarray(sample.event_index, dtype=np.int64)
    h_g1_sel, _ = hist(m_gen[sel], np.ones(sel.size))

    out = {
        'task': 'T8a-r V5.3',
        'purpose': 'gen-level FSR model comparison, C-Z pseudo-data event set',
        'seeds': {'embed': SEED_EMBED, 'kernel_draw': SEED_KERNEL_DRAW, 'n_rep': int(args.n_rep)},
        'selection': {
            'n_events': int(n_events),
            'n_selected_pairs': int(sel.size),
            'sum_weight': float(np.sum(sample.weight)),
            'embed_diag': {k: v for k, v in sample.diag.items() if k != 'cells'},
            'rebuild_mass_dev_GeV': float(sample.rebuild_mass_dev),
        },
        'grid': {'lo': GRID_LO, 'hi': GRID_HI, 'bin_width': GRID_BW},
        'samples': {},
        'comparisons': {},
        'timing_s': {'embed': embed_s, 'kernel_loop': kernel_s},
    }

    fits = {}
    fits['G1_all'] = fit.multi_start(fit.fit_poisson_data, window_slice(h_g1_all, edges), 'z',
                                     background='exponential', sigma0s=(0.5, 1.0, 2.0))
    fits['G1_sel'] = fit.multi_start(fit.fit_poisson_data, window_slice(h_g1_sel, edges), 'z',
                                     background='exponential', sigma0s=(0.5, 1.0, 2.0))
    fits['G2'] = fit.multi_start(fit.fit_weighted_sim, window_slice(h_g2, edges),
                                 window_slice(h_g2_w2, edges),
                                 'z', background='exponential', sigma0s=(0.5, 1.0, 2.0))
    fits['G3'] = fit.multi_start(fit.fit_weighted_sim, window_slice(h_g3, edges),
                                 window_slice(h_g3_w2, edges),
                                 'z', background='exponential', sigma0s=(0.5, 1.0, 2.0))

    out['samples']['G1_all'] = stats(h_g1_all, edges, 'CMS full-sim FSR, all pseudo-data events', fits['G1_all'])
    out['samples']['G1_sel'] = stats(h_g1_sel, edges, 'CMS full-sim FSR, events selected by the embedding window', fits['G1_sel'])
    out['samples']['G2'] = stats(h_g2, edges, 'donor kinematics + pre-radiation line shape + nominal kernel', fits['G2'])
    out['samples']['G3'] = stats(h_g3, edges, 'donor kinematics + pre-radiation line shape, no kernel', fits['G3'])

    def compare(a, b):
        sa, sb = out['samples'][a], out['samples'][b]
        fa, fb = sa['fit'], sb['fit']
        pa, pb = fa['params'], fb['params']
        res = {
            'ks_binned': ks_binned(h_of[a], h_of[b]),
            'delta_median_GeV': sb['median_GeV'] - sa['median_GeV'],
            'sigma68_ratio': sb['sigma68_GeV'] / sa['sigma68_GeV'],
            'd_mu_MeV': (pb.get('mu', float('nan')) - pa.get('mu', float('nan'))) * 1.0e3,
            'rel_mu_pct': 100.0 * (pb.get('mu', float('nan')) - pa.get('mu', float('nan'))) / pa.get('mu', float('nan')),
            'sigma_a_MeV': pa.get('sigma', float('nan')) * 1.0e3,
            'sigma_b_MeV': pb.get('sigma', float('nan')) * 1.0e3,
            'rel_sigma_pct': 100.0 * (pb.get('sigma', float('nan')) / pa.get('sigma', float('nan')) - 1.0),
        }
        return res

    h_of = {'G1_all': h_g1_all, 'G1_sel': h_g1_sel, 'G2': h_g2, 'G3': h_g3}
    out['comparisons']['G2_vs_G1_sel'] = compare('G1_sel', 'G2')
    out['comparisons']['G3_vs_G1_sel'] = compare('G1_sel', 'G3')
    out['comparisons']['G2_vs_G3'] = compare('G3', 'G2')
    out['comparisons']['G1_all_vs_G1_sel'] = compare('G1_all', 'G1_sel')

    # V5.5 attribution input: how much of the C-Z width bias the FSR-model
    # difference explains (width difference must be >= 70% of the closure bias).
    cz = None
    v4 = os.path.join(PROJECT, 'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V4_estimator.json')
    if os.path.exists(v4):
        with open(v4, 'r', encoding='utf-8') as fh:
            pv = json.load(fh)
        cz = pv.get('comparison', {}).get('cz', {})
    rel_sig = out['comparisons']['G2_vs_G1_sel']['rel_sigma_pct']
    rel_mu = out['comparisons']['G2_vs_G1_sel']['rel_mu_pct']
    cz_rel = (cz or {}).get('rel', {}).get('pearson', {}) if cz else {}
    frac = None
    if cz_rel.get('rel_sigma_pct'):
        frac = rel_sig / float(cz_rel['rel_sigma_pct'])
    out['v55_attribution_input'] = {
        'criterion': 'G2-G1 fitted-width difference explains >=70% of the C-Z closure width bias (V5.4)',
        'cz_closure_rel_sigma_pct_pearson': cz_rel.get('rel_sigma_pct'),
        'cz_closure_rel_mu_pct_pearson': cz_rel.get('rel_mu_pct'),
        'cz_closure_source': 'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V4_estimator.json comparison.cz.rel.pearson',
        'g2_minus_g1_rel_sigma_pct': rel_sig,
        'g2_minus_g1_rel_mu_pct': rel_mu,
        'explained_fraction': frac,
        'explains_width_bias': (None if frac is None else bool(frac >= 0.70)),
    }
    out['wall_s'] = time.time() - t0

    dest = os.path.join(PROJECT, args.out)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=2, allow_nan=True)
    print(json.dumps({
        'out': dest,
        'n_selected': int(sel.size),
        'G1_sel': {k: out['samples']['G1_sel'][k] for k in ('median_GeV', 'sigma68_GeV')},
        'G2': {k: out['samples']['G2'][k] for k in ('median_GeV', 'sigma68_GeV')},
        'G3': {k: out['samples']['G3'][k] for k in ('median_GeV', 'sigma68_GeV')},
        'fit_sigma_MeV': {'G1_sel': out['samples']['G1_sel']['fit']['params'].get('sigma'),
                          'G2': out['samples']['G2']['fit']['params'].get('sigma'),
                          'G3': out['samples']['G3']['fit']['params'].get('sigma')},
        'cmp': out['comparisons'],
        'v55': out['v55_attribution_input'],
        'wall_s': out['wall_s'],
    }, indent=2, allow_nan=True))


if __name__ == '__main__':
    main()