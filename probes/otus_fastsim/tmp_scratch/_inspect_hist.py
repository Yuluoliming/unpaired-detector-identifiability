import numpy as np, json
for f in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r2_w3_hist/ups1s_1S_plain.npz", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r_v8_hist/ups1s_fsr_v8.npz"]:
    z = np.load(f, allow_pickle=True)
    print("==", f)
    for k in z.files:
        a = z[k]
        print("   ", k, getattr(a, "shape", None), getattr(a, "dtype", None))
print(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r2_w3_hist/ups1s_1S_plain.json", encoding="utf-8").read()[:600])
print(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r_v8_hist/ups1s_fsr_v8.json", encoding="utf-8").read()[:600])
