
import numpy as np, json
ref=np.load(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T6/cache_h4/sample_b0_val.npz',allow_pickle=True)
print('ref keys:',ref.files)
for k in ref.files:
    a=ref[k]
    print(' ',k,a.shape,a.dtype)
rec=np.load(r'D:/otus_program_data/otus_fastsim/datasets/sim1235x_muons_v1/12354_TTbar/part-0000.npz',allow_pickle=True)
print('rec keys:',rec.files)
meta=json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T6/cache_h4/sample_b0_val_meta.json',encoding='utf-8'))
print('meta extra keys',list(meta.keys()))
