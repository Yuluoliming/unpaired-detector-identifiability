import numpy as np,glob
sh=sorted(glob.glob('D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_ss_v1/part-*.npz'))[0]
z=np.load(sh)
print(z.files)
for k in z.files:
    a=z[k]; print(k,a.shape,a.dtype, a[:3] if a.ndim==1 and a.size>3 else '')
