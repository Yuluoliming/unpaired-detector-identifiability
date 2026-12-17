
import numpy as np, os
def show(p, n=12):
    d = np.load(p, allow_pickle=False)
    print("==", os.path.basename(p), "nvars:", len(d.files))
    for k in d.files[:n]:
        a = d[k]
        print("  %-42s %-8s %s" % (k, a.dtype, a.shape))
    print("  ... last:", d.files[-n:])
show(r"D:\otus_program_data\otus_fastsim\priors\fsr_v2\z_qedoff_5k.npz")
show(r"D:\otus_program_data\otus_fastsim\priors\fsr_v2\fsr_kernel_v1.npz")
show(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure\z_mass_table_v1.npz")
