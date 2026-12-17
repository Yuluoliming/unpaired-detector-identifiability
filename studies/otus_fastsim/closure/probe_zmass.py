import numpy as np
d = np.load('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/z_mass_table_v1.npz')
print(list(d.keys()))
for k in d.keys(): print(k, d[k].dtype, d[k].shape)