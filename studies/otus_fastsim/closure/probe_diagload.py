
import numpy as np
z = np.load('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r3_work/diag_ups_nominal.npz', allow_pickle=True)
order=[str(x) for x in np.atleast_1d(z['order'])[0].split(',')] if np.atleast_1d(z['order']).size==1 else [str(x) for x in z['order']]
print('order', order)
tot=0; rows=0
for k in z.files:
    tot+=z[k].nbytes
print('keys', len(z.files), 'total MB %.1f' % (tot/1e6))
for nm in order:
    r=z[nm+'__rows']; c=z[nm+'__cols']; w=z[nm+'__w']; w2=z[nm+'__w2']
    rows+=r.size
    print(nm, r.size, r.dtype, c.dtype, w.dtype, 'MB %.1f' % ((r.nbytes+c.nbytes+w.nbytes+w2.nbytes)/1e6))
print('rows', rows)
