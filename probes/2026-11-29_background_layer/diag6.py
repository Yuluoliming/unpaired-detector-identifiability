import numpy as np, json
a = np.load(r"C:\Users\AhrixMarin\Desktop\otus_program\probes\2026-11-29_background_layer\bg_fitlayer_arrays.npz")
for res, w in (("Z", 1.0), ("J", 10.0)):
    for c in ([4, 8, 9, 13, 14, 19] if res == "Z" else [2, 3, 7, 8, 12, 13, 17, 18]):
        v = a["%s_%d_v_b" % (res, c)]; s = a["%s_%d_s0" % (res, c)]; mu = a["%s_%d_mu_b" % (res, c)]
        k = s > 50
        if not k.any():
            continue
        print("%s %2d  v_b/w^2 %.3f  (uniform 0.0833)  counts %d-%d" % (res, c, np.median(v[k]) / w**2, s[k].min(), s[k].max()))
rng = np.random.default_rng(7)
T, n = 400, 500
emp = np.empty((T, 3)); ana = np.empty((T, 3))
for t in range(T):
    for i, kind in enumerate(("uniform", "gauss", "mod")):
        if kind == "uniform":
            z = rng.random(n)
        elif kind == "gauss":
            z = rng.normal(0.5, np.sqrt(1/12), n)
        else:
            z = rng.standard_t(4, n) * 0.1
        v = z.var(ddof=1); m4 = ((z - z.mean())**4).mean()
        emp[t, i] = v
        ana[t, i] = (m4 - v*v) / (n - 1)
print("formula check (empirical / analytic) uniform %.3f gauss %.3f t4 %.3f" % tuple(np.var(emp, 0) / np.var(ana, 0)))
