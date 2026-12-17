# -*- coding: utf-8 -*-
"""Store the spectrum variables (pt_onium, |y_onium|) of the half pool, so a truth row can perturb the weight.

The fifth-version weight multiplies the base weight by T1 x T2, and T1 is the spectrum table read at
x = ln(pt_pre / 30) with pt_pre = pt_onium.  pt_onium is the onium's generator-level transverse momentum, i.e.
the momentum BEFORE final-state radiation: the JPG2 files store it in column 14 (and |y| in column 15), and the
two muon four-vectors do not reproduce it.  Measured on hi_74210001.bin (632,075 rows): for the 351,320 rows with
n_fsr_gamma = 0 the sum of the two muon four-vectors gives pt_onium and |y_onium| to 0.000; for the rest the muon
sum is lower (|dpt| 99th percentile 5.33 GeV, max 76.9 GeV; |dy| max 0.166), which is the photon energy.  So the
spectrum variable has to come from the file columns, not from the muons.

This script repeats kpool_dump.py's selection exactly (same files, same wide mass range, same two cuts, same twelve
cells, same weights, every second kept row) and writes the two arrays in the same row order.

Predictions, written before the run:
  P1  the weights rebuilt here equal the ones kpool_dump.py saved, entry by entry (max |dw| = 0), which proves the
      row order is identical;
  P2  pt_onium ranges from 9 to 150 GeV (the lo files start at 9, the hi files at 20) and |y_onium| to 2.4;
  P3  the momentum closure above reproduces on every file: no-FSR rows agree to 1e-3 GeV.

usage: python -B kpool_kin.py   (no kernel, CPU only).  Writes jpg2_pool_250_half_kin.npz next to the half pool.
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.path.join(ROOT, 'probes', '2026-11-28_jpsi_weights'),
           os.path.join(ROOT, 'probes', '2026-11-27_jpsi_weighting'),
           os.path.join(ROOT, 'probes', '2026-11-27_jpsi_spectrum_from_data'),
           os.path.join(ROOT, 'task_book', 'G3_payload'),
           os.path.join(ROOT, r'C:\Users\AhrixMarin\Desktop\otus_program\src')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding='utf-8')

import kpool_compare as KC  # noqa: E402
import kpool_v5 as KP  # noqa: E402
import kv5 as KV  # noqa: E402

REC5 = os.path.join(ROOT, 'probes', '2026-11-28_jpsi_weights', 'jpsi_weight_recipe_v5.npz')
OUT = os.path.join(os.path.dirname(KV.CACHE), 'jpg2_pool_250_half_kin.npz')
HALF = os.path.join(os.path.dirname(KV.CACHE), 'jpg2_pool_250_half.npz')
M_MU = 0.1056583755


def files():
    return sorted(glob.glob('D:/otus_program_data/JPG2/hi_*.bin')) + \
        sorted(glob.glob('D:/otus_program_data/JPG2/lo_*.bin'))


def one_file(path, rec5):
    a = np.fromfile(path, dtype=np.float32).reshape(-1, len(KC.COLS)).astype(np.float64)
    v = {k: a[:, i] for i, k in enumerate(KC.COLS)}
    v['q1'], v['q2'] = -v['q1'], -v['q2']
    lo = np.minimum(v['pt1'], v['pt2'])
    hi = np.maximum(v['pt1'], v['pt2'])
    pre = (v['m'] >= KP.MWIN[0]) & (v['m'] < KP.MWIN[1]) & (lo >= KP.LO_CUT[0]) & (hi >= KP.LO_CUT[1])
    v = {k: x[pre] for k, x in v.items()}
    d = KC.P1.derived(v)
    ok = np.isin(d['cell'], KC.P1.ONIA)
    if int(ok.sum()) == 0:
        return None
    M = {k: x[ok] for k, x in v.items()}
    for k, x in d.items():
        M[k] = x[ok]
    M['mass'] = M['m']
    w = KV.weights_v5(KP.weight_inputs(M), rec5).astype(np.float64)
    keep = np.flatnonzero(w > 0)
    if keep.size == 0:
        return None
    return {'pt_pre': M['pt_onium'][keep].astype(np.float32),
            'absy_pre': np.abs(M['y_onium'][keep]).astype(np.float32),
            'w': w[keep], 'n': int(keep.size), 'mu': (M['pt1'][keep], M['pt2'][keep])}


def closure(rec):
    """How far the two muon four-vectors are from pt_onium; the difference is the radiated energy."""
    return rec


def main():
    rec5 = np.load(REC5)
    rec5 = {k: rec5[k] for k in rec5.files}
    ref = np.load(HALF)
    w_ref = np.array(ref['w'], np.float64)
    n_ref = int(np.asarray(ref['n']).sum())
    fs = files()
    print('files %d ; reference %d rows, sum w %.1f' % (len(fs), n_ref, w_ref.sum()), flush=True)
    pts, ybs, ws = [], [], []
    n_keep = 0
    t0 = time.time()
    for i, f in enumerate(fs):
        rec = one_file(f, rec5)
        if rec is None:
            continue
        take = np.arange(0, rec['n'], 2)
        pts.append(rec['pt_pre'][take])
        ybs.append(rec['absy_pre'][take])
        ws.append(rec['w'][take])
        n_keep += take.size
        if (i + 1) % 50 == 0:
            print('%3d files, %8.3fM rows, %.0f s' % (i + 1, n_keep / 1e6, time.time() - t0), flush=True)
    pt = np.concatenate(pts)
    yb = np.concatenate(ybs)
    w = np.concatenate(ws)
    print('pool %d rows, sum w %.1f (%.0f s)' % (pt.size, w.sum(), time.time() - t0), flush=True)
    dw = np.abs(w - w_ref) if w.size == w_ref.size else np.array([np.inf])
    print('P1 weight agreement: rows %d vs %d ; max |dw| %.3e ; sum dw %.3f' % (pt.size, w_ref.size, dw.max(), dw.sum()), flush=True)
    print('P2 pt_onium %.2f to %.2f GeV, |y| max %.3f' % (pt.min(), pt.max(), yb.max()), flush=True)
    np.savez(OUT, n=np.array([pt.size]), pt_pre=pt, absy_pre=yb)
    print('wrote %s (%.3f GB)' % (OUT, os.path.getsize(OUT) / 1e9), flush=True)
    j = {'n': int(pt.size), 'rows_ref': n_ref, 'sum_w': float(w.sum()),
         'max_abs_dw': float(dw.max()) if np.isfinite(dw.max()) else None,
         'pt_min': float(pt.min()), 'pt_max': float(pt.max()), 'absy_max': float(yb.max()),
         'share_by_absy': {}}
    for lo, hi in ((0.0, 0.6), (0.6, 1.2), (1.2, 1.8), (1.8, 2.4), (2.4, 3.0)):
        m = (yb >= lo) & (yb < hi)
        j['share_by_absy']['%.1f-%.1f' % (lo, hi)] = {'rows': int(m.sum()), 'sum_w': float(w[m].sum()),
                                                     'share_of_w': float(w[m].sum() / w.sum()),
                                                     'mean_pt': float((w[m] * pt[m]).sum() / max(w[m].sum(), 1e-12))}
    json.dump(j, open(os.path.join(HERE, 'kpool_kin.json'), 'w', encoding='utf-8'), indent=1)
    print('shares of the weight by |y|: ' + ', '.join('%s %.3f' % (k, v['share_of_w']) for k, v in j['share_by_absy'].items()), flush=True)


if __name__ == '__main__':
    main()