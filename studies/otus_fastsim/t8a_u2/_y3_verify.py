
import numpy as np, os, sys, json, hashlib
sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\src"))
from otus_fastsim.truth import fsr_kernel as fk
v1 = np.load(r"D:\otus_program_data\otus_fastsim\priors\fsr_v2\fsr_kernel_v1.npz", allow_pickle=False)
v2 = np.load(r"D:\otus_program_data\otus_fastsim\priors\fsr_v2\fsr_kernel_v2.npz", allow_pickle=False)
print("keys equal:", set(v1.files)==set(v2.files), "n:", len(v2.files))
for st in ("jpsi","psi2s","ups1s","z"):
    k1 = fk.FsrKernel.load(r"D:\otus_program_data\otus_fastsim\priors\fsr_v2\fsr_kernel_v1.npz", state=st)
    k2 = fk.FsrKernel.load(r"D:\otus_program_data\otus_fastsim\priors\fsr_v2\fsr_kernel_v2.npz", state=st)
    print(st, "bins", len(k1.bins), len(k2.bins), "n_eff v1", np.round(k1.n_eff(),1), "v2", np.round(k2.n_eff(),1), "same_weight", all(np.array_equal(a["weight"],b["weight"]) for a,b in zip(k1.bins,k2.bins)))
print("Z v2 x1 dtype", v2["23__onia_bin0_x1"].dtype, "weight dtype", v2["23__onia_bin0_weight"].dtype)
print("v1 sha256:", hashlib.sha256(open(r"D:\otus_program_data\otus_fastsim\priors\fsr_v2\fsr_kernel_v1.npz","rb").read()).hexdigest())
m = np.load(r"D:\otus_program_data\otus_fastsim\priors\fsr_v2\z_mass_table_v2.npz")
print("mass table v2 keys", m.files, "n", m["onia_m"].size, "dtype", m["onia_m"].dtype)
j = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a-r3\Y3_z_kernel.json", encoding="utf-8"))
print("json size", os.path.getsize(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a-r3\Y3_z_kernel.json"))
print("one_minus_x_event_q50_q95_q99 new/old:", j["z_kernel_new"]["one_minus_x_event_q50_q95_q99"], j["z_kernel_old"]["one_minus_x_event_q50_q95_q99"])
print("w5 cross:", json.dumps(j["z_kernel_comparison"]["w5_2_cross_check"], ensure_ascii=False))
print("y2 present:", j["y2_dependency"].get("present"))
