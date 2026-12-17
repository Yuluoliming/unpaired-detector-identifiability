import numpy as np, json
d=np.load('D:/otus_program_data/otus_fastsim/anchors/data_hist_v2.npz')
print('keys', list(d.keys()))
print('hist_z shape', d['hist_z'].shape, 'edges_z', d['edges_z'][:3], d['edges_z'][-1])
h=d['hist_z']; print('n_window_z', d['n_window_z'])