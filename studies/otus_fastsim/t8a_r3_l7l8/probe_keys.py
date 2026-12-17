import sys, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
for fn in (r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure\chain_o_conia_jpsi.npz", r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_l7l8\l8_chain_o_jpsi_A.npz", r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure\chain_e_jpsi_v7_nominal_nominal.npz"):
    z=np.load(fn); print(fn, z.files, {k:(z[k].shape,str(z[k].dtype)) for k in z.files})
