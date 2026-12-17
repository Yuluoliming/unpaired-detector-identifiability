import numpy as np, json, os
p = np.load(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/cz_pseudo_val.npz')
print('keys:', p.files)
for k in p.files:
    a = p[k]
    print(k, a.dtype, a.shape)
print('n_val_events', p['n_val_events'] if 'n_val_events' in p.files else None)
for k in p.files:
    if p[k].dtype.kind in 'fiu' and p[k].ndim==1:
        a=p[k]
        print('%-16s min %.6g max %.6g mean %.6g' % (k, np.nanmin(a), np.nanmax(a), np.nanmean(a)))