
import os, numpy as np
p = os.path.join(r"D:\otus_program_data\otus_fastsim\priors", "fsr_v2", "fsr_kernel_v1.npz")
z = np.load(p, allow_pickle=False)
print("n_keys", len(z.files))
print("states", sorted({k.split("__")[0] for k in z.files}))
for k in sorted(z.files):
    if k.startswith("23__"):
        print(k, z[k].shape, z[k].dtype)
for st in ("443","100443","553"):
    for b in range(3):
        ks = [k for k in z.files if k.startswith(st + "__onia_bin%d_" % b)]
        shapes = {k.split("__onia_bin%d_" % b)[1]: z[k].shape[0] for k in ks}
        print(st, "bin", b, shapes)
