import numpy as np
z = np.load(r'D:\otus_program_data\otus_fastsim\anchors\data_hist_v2.npz')
for k in z.files:
    a = z[k]
    print(k, a.shape, a.dtype, (a[:4] if a.ndim==1 and a.size<30 else ''))
