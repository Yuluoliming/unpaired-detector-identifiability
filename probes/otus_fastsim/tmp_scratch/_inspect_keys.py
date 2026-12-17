import numpy as np
for f in ["D:/otus_program_data/otus_fastsim/priors/fsr_v2/z_fsr_v2.npz", "D:/otus_program_data/otus_fastsim/priors/fsr_v2/fsr_kernel_v1.npz",
          "D:/otus_program_data/otus_fastsim/priors/fsr_v2/fsr_kernel_v1.npz"]:
    z = np.load(f, allow_pickle=True)
    print("==", f, "nkeys", len(z.files))
    print("  ", z.files)
