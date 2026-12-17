# -*- coding: utf-8 -*-
"""The spectrum weight's one-sigma ellipse per |y| node, and why the statistical error alone is too small.

The injection complement's truth class (section 6 of
task_book/OTUS_PROJECT_DATA_STAGE_INJECTION_COMPLEMENT_DRAFT_2026-11-29.md) asks for one point per input group at
plus and minus one sigma.  The J/psi spectrum weight is a three-parameter curve (normalisation, index, curvature)
at each of the seven |y| nodes of Y7; the fit that produces it is spectrum_fit5.fit, and the covariance the fit
itself reports is the inverse of A^T diag(pt^2 / vpt) A, where A is the same block design matrix the fit builds.

Two numbers per node are written: the statistical one from that covariance, and the spread between the fit on the
low sideband only and the fit on the high sideband only.  The second is what the two halves of the data disagree
by on the index, and the fit's chi2/ndf (2845.57 / 717) says the statistical error is about a factor two too
small, so the band used for the injection is the quadrature sum.  For the normalisation and the curvature there is
no sideband pair computed here, so those two use the statistical error and that is written down as a gap.

Predictions, written before the run:
  S1  the index's statistical one-sigma is 0.0025 to 0.0075, largest at |y| = 2.17 (node 6);
  S2  the sideband half-spread is 0.026 to 0.041, i.e. eight to twenty times the statistical error, so the band is
      set by the sidebands and not by the fit's own covariance;
  S3  the degrees of freedom are 33 (21 parameters plus the twelve free efficiency entries).

usage: python -B kspec.py   (CPU, about 90 s).  Writes kspec_sigma.json.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (os.path.join(ROOT, 'probes', '2026-11-28_jpsi_weights'),
           os.path.join(ROOT, 'probes', '2026-11-27_jpsi_spectrum_from_data')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding='utf-8')

import jpsi_weights_v5 as V5  # noqa: E402
import spectrum_fit3 as H  # noqa: E402
import spectrum_fit5 as S5  # noqa: E402

A, V4, W1, Y7, J_CELLS = V5.A, V5.V4, V5.W1, V5.Y7, V5.J_CELLS


def design(dh, par0):
    ny, K = len(Y7) - 1, H.K
    xk = np.log(np.sqrt(H.PT_EDGES[1:] * H.PT_EDGES[:-1]) / 30.0)
    XL = H.XL
    xm, mn = np.maximum(xk, XL), np.minimum(xk - XL, 0.0)
    Amat = np.zeros((ny * K, 3 * ny))
    for j in range(ny):
        Amat[j * K:(j + 1) * K, 3 * j:3 * j + 3] = np.stack([np.ones(K), -xk, -(0.5 * xm * xm + XL * mn)], axis=1)
    valid = (dh['pt'] > 300.0).ravel()
    Av = Amat[valid]
    wk = dh['pt'].ravel()[valid] ** 2 / dh['vpt'].ravel()[valid]
    return Av, wk, valid


def main():
    t0 = time.time()
    files, M, b, D0, sig = V4.setup()
    print('setup %.0f s ; model rows %d' % (time.time() - t0, M['mass'].size), flush=True)
    del D0
    with open(os.path.join(os.path.dirname(HERE), '2026-11-28_background_unified', 'ss_template.json'),
              encoding='utf-8') as f:
        sst = json.load(f)['data']['J']
    OS, SS = A.load_regions_with_mass('dimuon_pairs_v1'), A.load_regions_with_mass('dimuon_pairs_ss_v1')
    ab = W1.above(OS)
    B = {}
    for c in J_CELLS:
        B[c] = sst[str(c)]['share_k_linear'] * float((ab & (OS['cell'] == c) & (OS['region'] == 0)).sum())
    sw = SS['region'] == 0
    ss_window = {'cell': SS['cell'][sw], 'm': SS['m'][sw]}
    DD, a_lo, a_hi = V5.data_set(OS, ss_window, B, 'main')
    keep = (DD['mu_lo'] >= 8.5) & (DD['mu_hi'] >= 13.5)
    dh = S5.data_hists(DD, keep, Y7)
    rec = np.load(os.path.join(ROOT, 'probes', '2026-11-28_jpsi_weights', 'jpsi_weight_recipe_v5.npz'))
    par0 = rec['par'].copy()
    Av, wk, valid = design(dh, par0)
    cov = np.linalg.inv(Av.T @ (Av * wk[:, None]))
    ny = len(Y7) - 1
    sd = np.sqrt(np.diag(cov)).reshape(ny, 3)
    ndf = int(valid.sum()) - int(cov.shape[0])
    print('ndf %d ; stat sigma per node (normalisation, index, curvature):' % ndf, flush=True)
    for j in range(ny):
        print('  node %d (|y| %.3f): %.5f %.5f %.5f' % (j, rec['y_nodes'][j], sd[j, 0], sd[j, 1], sd[j, 2]), flush=True)
    wj = json.load(open(os.path.join(ROOT, 'probes', '2026-11-28_jpsi_weights', 'jpsi_weights_v5.json'),
                        encoding='utf-8'))
    lo = [v for k, v in wj.items() if 'low sideband' in k and isinstance(v, dict) and 'index_at_30' in v]
    hi = [v for k, v in wj.items() if 'high sideband' in k and isinstance(v, dict) and 'index_at_30' in v]
    print('sideband variants: %d low, %d high' % (len(lo), len(hi)), flush=True)
    half = None
    if lo and hi:
        half = 0.5 * np.abs(np.array(lo[0]['index_at_30']) - np.array(hi[0]['index_at_30']))
        print('index half-spread: ' + ' '.join('%.4f' % v for v in half), flush=True)
    nodes = []
    for j in range(ny):
        d = {'absy_node': float(rec['y_nodes'][j]),
             'sigma_norm': float(sd[j, 0]), 'sigma_index': float(sd[j, 1]), 'sigma_curv': float(sd[j, 2]),
             'index_low': float(lo[0]['index_at_30'][j]) if lo else None,
             'index_high': float(hi[0]['index_at_30'][j]) if hi else None,
             'index_half_spread': float(half[j]) if half is not None else None,
             'sigma': [float(sd[j, 0]), float(np.hypot(sd[j, 1], half[j]) if half is not None else sd[j, 1]),
                       float(sd[j, 2])]}
        nodes.append(d)
    out = {'ndf': ndf, 'chi2': float(wj['main']['chi2']), 'ndf_fit': int(wj['main']['ndf']),
           'chi2_over_ndf': float(wj['main']['chi2'] / wj['main']['ndf']),
           'par': par0.tolist(), 'y_nodes': [float(v) for v in rec['y_nodes']],
           'y_edges': [float(v) for v in Y7], 'nodes': nodes,
           'band': 'index = sqrt(stat^2 + half_spread^2) ; norm and curv = stat only',
           'source': 'A^T diag(pt^2/vpt) A from spectrum_fit5.data_hists + aggregate; sidebands from jpsi_weights_v5.json'}
    json.dump(out, open(os.path.join(HERE, 'kspec_sigma.json'), 'w', encoding='utf-8'), indent=1)
    print('wrote kspec_sigma.json  %.0f s' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()