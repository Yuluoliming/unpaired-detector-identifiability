
import numpy as np
from pathlib import Path
p = Path("D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v0/part-0000.npz")
z = np.load(p, allow_pickle=False)
print(sorted(z.files))
print("n", z["gen_pt"].shape, z["gen_pt"].dtype, z["split"].dtype, np.unique(z["split"]))
print("charge", np.unique(z["gen_charge"]), z["gen_charge"].dtype)
