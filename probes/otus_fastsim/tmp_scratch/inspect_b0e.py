
import json, numpy as np
z = np.load("D:/otus_program_data/otus_fastsim/artifacts/b0e_quantiles_v2.npz")
print("npz keys:", list(z.keys()))
for k in z.keys():
    print(k, z[k].shape, z[k].dtype)
meta = json.load(open("D:/otus_program_data/otus_fastsim/artifacts/b0e_quantiles_v2.json", encoding="utf-8"))
print("json top keys:", list(meta))
for k,v in meta.items():
    s = json.dumps(v, ensure_ascii=False)
    print(k, ":", s[:300])
