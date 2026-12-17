import numpy as np
a=np.load('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r_v8_hist/psi2s_fsr_smoke.npz'); b=np.load('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r_v8_hist/psi2s_fsr_v8.npz')
print('smoke hist sum', a['hist'].sum(), 'v8 sum', b['hist'].sum())
print('same?', np.array_equal(a['hist'],b['hist']))
c=np.load('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r_v8_hist/psi2s_nofsr_v8.npz')
print('nofsr sum', c['hist'].sum())
print('cell0 fsr sum', b['hist'][0].sum(), 'nofsr cell0', c['hist'][0].sum())