import numpy as np
p = r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/experiments/ppzee/otus_results-dataset=ppzee_test.npz"
d = np.load(p, allow_pickle=True)
for k in d.files:
    a = d[k]
    print(k, getattr(a, "shape", None), getattr(a, "dtype", None))
