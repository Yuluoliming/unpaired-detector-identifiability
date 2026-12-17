import numpy as np, glob
for p in ['C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_o_cz.npz','C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_e_z_nominal_nominal_nominal.npz','C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_o_conia_ups1s.npz','C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_e_ups1s_nominal_nominal_nominal.npz']:
    d = np.load(p)
    print(p)
    print('  keys:', list(d.keys())[:12], '... total', len(d.keys()))