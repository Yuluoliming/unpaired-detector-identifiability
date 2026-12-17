# -*- coding: utf-8 -*-
"""T8a-r V7: aggregate all closure cases into verify/T8a-r/V7_closure.json.

Reads the per-run closure JSONs written by code/t8a_u6_compare.py and
code/t8a_r_v7_ups.py, gathers the merged (E-O)/O numbers, and tabulates the
D20 items 1-3 (kernel variant, closure residual itself, window/sideband
variant) plus the Upsilon N_os convergence check required by V7 item 4.
No new fits are performed here.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

SETS = {
    'jpsi': {'nominal': 'conia_jpsi_v7nominal', 'variation': 'conia_jpsi_v7variation',
             'single': 'conia_jpsi_v7single', 'ebkg': 'conia_jpsi_v7ebkg',
             'file': 'V7_closure_jpsi.json'},
    'psi2s': {'nominal': 'conia_psi2s_v7nominal', 'variation': 'conia_psi2s_v7variation',
              'single': 'conia_psi2s_v7single', 'ebkg': 'conia_psi2s_v7ebkg',
              'file': 'V7_closure_psi2s.json'},
    'ups1s': {'nos50': 'conia_ups1s_nos50', 'nos100': 'conia_ups1s_nos100',
              'nos200': 'conia_ups1s_nos200', 'ebkg': 'conia_ups1s_ebkg',
              'variation': 'conia_ups1s_var', 'single': 'conia_ups1s_single'},
}
FILES = {'jpsi': ['V7_closure_jpsi.json'],
         'psi2s': ['V7_closure_psi2s.json'],
         'ups1s': ['V7_closure_ups1s.json', 'V7_closure_ups1s_nos100.json',
                   'V7_closure_ups1s_nos200.json', 'V7_closure_ups1s_ebkg.json',
                   'V7_closure_ups1s_var.json', 'V7_closure_ups1s_single.json']}
N_OS = {'jpsi': {'nominal': 50, 'variation': 50, 'single': 50, 'ebkg': 50},
        'psi2s': {'nominal': 50, 'variation': 50, 'single': 50, 'ebkg': 50},
        'ups1s': {'nos50': 50, 'nos100': 100, 'nos200': 200, 'ebkg': 200,
                  'variation': 200, 'single': 200}}
FLAG_MU = 0.05
FLAG_SIGMA = 1.0
NOS_CONV = 1.0


def load_cases(root, res):
    cases = {}
    for name in FILES[res]:
        path = os.path.join(root, 'verify', 'T8a-r', name)
        if not os.path.exists(path):
            continue
        with open(path, encoding='utf-8') as fh:
            cases.update(json.load(fh).get('cases', {}))
    return cases


def one(case):
    m = case['merged']
    out = {'rel_mu_pct': float(m['rel_mu_pct']), 'rel_sigma_pct': float(m['rel_sigma_pct']),
           'mu_O': float(m['mu_O']), 'mu_E': float(m['mu_E']),
           'sigma_O': float(m['sigma_O']), 'sigma_E': float(m['sigma_E']),
           'chi2_ndf_O': float(m['chi2_ndf_O']), 'chi2_ndf_E': float(m['chi2_ndf_E'])}
    b = case.get('boot')
    if b:
        out['boot'] = {k: b.get(k) for k in ('n_ok', 'rel_mu_pct_mean', 'rel_mu_pct_err',
                                            'rel_mu_q16', 'rel_mu_q84', 'rel_sigma_pct_mean',
                                            'rel_sigma_pct_err', 'rel_sigma_q16', 'rel_sigma_q84')}
    fl = case.get('flag') or {}
    out['flag'] = {'mu_significant': bool(fl.get('mu_significant', False)),
                   'sigma_significant': bool(fl.get('sigma_significant', False))}
    return out


def diff(a, b):
    return {'d_rel_mu_pp': a['rel_mu_pct'] - b['rel_mu_pct'],
            'd_rel_sigma_pp': a['rel_sigma_pct'] - b['rel_sigma_pct']}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='.')
    ap.add_argument('--out', default='C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure.json')
    args = ap.parse_args(argv)
    payload = {'task': 'T8a-r', 'step': 'V7', 'flag_criteria': {
        'rel_mu_pct': FLAG_MU, 'rel_sigma_pct': FLAG_SIGMA,
        'note': 'pre-registered T8a markers; R14: marking/attribution only'}, 'regions': {}}
    for res in ('jpsi', 'psi2s', 'ups1s'):
        cases = load_cases(args.root, res)
        got = {}
        for tag, key in SETS[res].items():
            if tag == 'file' or key not in cases:
                continue
            got[tag] = one(cases[key])
            got[tag]['n_os'] = N_OS[res][tag]
        block = {'cases': got}
        if res == 'ups1s':
            # V4 item 3 changes the Upsilon nominal N_os to 200, so the D20 items use nos200 as nominal.
            nominal_tag = 'nos200' if 'nos200' in got else 'nos50'
            d20 = {'nominal_tag': nominal_tag, 'nominal_n_os': N_OS[res][nominal_tag]}
            if 'variation' in got and nominal_tag in got:
                d20['item3_window_variation_minus_nominal'] = diff(got['variation'], got[nominal_tag])
            if 'single' in got and nominal_tag in got:
                d20['item1_kernel_single_minus_nominal'] = diff(got['single'], got[nominal_tag])
            if 'ebkg' in got and nominal_tag in got:
                d20['ebkg_minus_nominal'] = diff(got['ebkg'], got[nominal_tag])
            if nominal_tag in got:
                d20['item2_closure_residual_nominal'] = {
                    'rel_mu_pct': got[nominal_tag]['rel_mu_pct'],
                    'rel_sigma_pct': got[nominal_tag]['rel_sigma_pct']}
            seq = [(t, got[t]['n_os'], got[t]['rel_mu_pct'], got[t]['rel_sigma_pct'])
                   for t in ('nos50', 'nos100', 'nos200') if t in got]
            block['n_os_sequence'] = [{'tag': t, 'n_os': n, 'rel_mu_pct': m, 'rel_sigma_pct': s}
                                      for t, n, m, s in seq]
            if len(seq) >= 3:
                dsig = abs(seq[-1][3] - seq[0][3])
                block['n_os_convergence'] = {'from_n_os': seq[0][1], 'to_n_os': seq[-1][1],
                                             'd_rel_sigma_pp': dsig,
                                             'threshold_pp': NOS_CONV,
                                             'converged': bool(dsig <= NOS_CONV),
                                             'note': 'V7 item 4; >1 pp would read estimator-unconverged'}
        else:
            d20 = {}
            d20['item2_closure_residual_nominal'] = {
                'rel_mu_pct': got['nominal']['rel_mu_pct'], 'rel_sigma_pct': got['nominal']['rel_sigma_pct']}
            if 'variation' in got:
                d20['item3_window_variation_minus_nominal'] = diff(got['variation'], got['nominal'])
            if 'single' in got:
                d20['item1_kernel_single_minus_nominal'] = diff(got['single'], got['nominal'])
            if 'ebkg' in got:
                d20['ebkg_minus_nominal'] = diff(got['ebkg'], got['nominal'])
        block['d20_items_1_3'] = d20
        block['caveats'] = [
            'E-bkg injects cross-event pairs that must still pass the peak-window cut in embed_pairs, so the injected background exists only inside the peak window (sharp truncation at the fit-range edge); a smooth background function cannot absorb this. The E-bkg width inflation is therefore dominated by this procedural artefact (same procedure as T8a; rules unchanged).',
        ]
        if res == 'ups1s':
            block['caveats'].append(
                'Upsilon merged fit uses the single-CB estimator (V4 item 2); the T8a joint 1S+2S+3S aggregate is kept only as a cross-check (see V4_estimator.json).')
        payload['regions'][res] = block
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as fh:
        json.dump(payload, fh, indent=2, allow_nan=True)
    print(json.dumps({r: {t: {'rel_mu': round(v['rel_mu_pct'], 5),
                            'rel_sigma': round(v['rel_sigma_pct'], 5),
                            'flag_sigma': v['flag']['sigma_significant']}
                        for t, v in b['cases'].items()}
                      for r, b in payload['regions'].items()}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())