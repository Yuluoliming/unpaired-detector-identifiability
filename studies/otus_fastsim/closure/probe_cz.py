import numpy as np, json
d = np.load('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/cz_pseudo_val.npz')
print(list(d.keys()))
for k in list(d.keys()):
    print(k, d[k].dtype, d[k].shape)
print('n', d[list(d.keys())[0]].size)