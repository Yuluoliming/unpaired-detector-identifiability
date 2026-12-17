import sys, json; sys.path.insert(0,'code')
import numpy as np
from ml.shape_objective import (load_shape_targets, ETA_EDGES, PT_EDGES, N_ETA, N_PT,
                                MIN_WINDOW, _bin_of, SUMMARY, HISTS)
summ = json.loads(SUMMARY.read_text(encoding='utf-8'))
hz = np.load(HISTS)
spec = summ['regions']['z']
h = hz['h_z']; edges = hz['m_edges_z']
print('h_z shape', h.shape, 'm range', edges[0], edges[-1])
for s in spec['slices']:
    if not s.get('usable') or s['n_window'] < MIN_WINDOW:
        continue
    f = s['fit']; sigma = float(f['sigma'])
    if not np.isfinite(sigma) or sigma <= 0: 
        print('  sigma bad', abseta); continue
    ieta = _bin_of(0.5*(s['abseta'][0]+s['abseta'][1]), ETA_EDGES, N_ETA)
    ipt  = _bin_of(0.5*(s['apt'][0]+s['apt'][1]), PT_EDGES, N_PT)
    counts = h[:, ieta, ipt].astype(np.float64)
    nb = max(3, len(counts)//8)
    bkg = float(np.median(np.r_[counts[:nb], counts[-nb:]]))
    sig = np.clip(counts - bkg, 0.0, None)
    print(f"  usable slice abseta={s['abseta']} apt={s['apt']} -> ieta={ieta} ipt={ipt} "
          f"counts.sum={counts.sum():.0f} bkg={bkg:.1f} sig.sum={sig.sum():.0f} "
          f"-> {'SKIP' if sig.sum()<=0 else 'KEEP'}")
t = load_shape_targets()
print('\ntargets for z:', {k:v['n'] if isinstance(v,dict) and 'n' in v else v for k,v in t.items() if k[0]=='z'})
print('total target bins:', len(t), '| regions:', sorted({k[0] for k in t}))
