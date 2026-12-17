
import json, numpy as np
k = np.load("D:/otus_program_data/otus_fastsim/priors/fsr_v2/fsr_kernel_v1.npz")
print("kernel files", len(k.files))
for f in ["23__onia_bin0_x1","23__onia_bin0_x2","23__onia_bin0_dth1","23__onia_bin0_dphi1","23__onia_bin0_weight"]:
    print(f, k[f].dtype, k[f].shape, "min", k[f].min(), "max", k[f].max())
x1 = k["23__onia_bin0_x1"].astype(np.float64); x2 = k["23__onia_bin0_x2"].astype(np.float64)
print("mean 1-x over muons", np.mean(0.5*((1-x1)+(1-x2))))
print("frac x<0.1667", np.mean(np.concatenate([x1,x2])<0.1667), "min", np.min(np.concatenate([x1,x2])))
u6 = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_e_z_nominal_nominal_nominal.json", encoding="utf-8"))
print(json.dumps(u6, indent=1)[:3000])
