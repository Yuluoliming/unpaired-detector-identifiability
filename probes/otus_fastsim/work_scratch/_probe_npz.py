import numpy as np
for p in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_o_cz.npz","C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_o_conia_jpsi.npz","C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/cz_pseudo_val.npz","C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/conia_pseudo_jpsi.npz"]:
    z = np.load(p, allow_pickle=True)
    print(p)
    for k in z.files:
        a = z[k]
        print("   ", k, a.dtype, a.shape)
