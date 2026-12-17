
import numpy as np, os
def load(p):
    with np.load(p, allow_pickle=True) as z: return {k: z[k] for k in z.files}
for name in ("K", "S", "Z", "D", "F"):
    pa = "studies/GDRV2/cfg_%s.npz" % name
    pb = "studies/G3-r/parts/config_%s.npz" % name
    if not (os.path.exists(pa) and os.path.exists(pb)):
        print(name, "missing", os.path.exists(pa), os.path.exists(pb)); continue
    a, b = load(pa), load(pb)
    worst = 0.0; which = ""
    for k in sorted(set(a) & set(b)):
        x, y = np.asarray(a[k]), np.asarray(b[k])
        if x.dtype.kind not in "fiu" or y.dtype.kind not in "fiu":
            continue
        if x.shape != y.shape:
            print(name, k, "shape", x.shape, y.shape); continue
        d = np.abs(x.astype(float) - y.astype(float))
        rel = float((d / np.maximum(np.abs(y.astype(float)), 1e-300)).max()) if np.any(y) else float(d.max())
        if rel > worst:
            worst, which = rel, k
    print("%s: shared numeric keys %d, worst relative difference %.3e (%s)" % (name, len(set(a) & set(b)), worst, which))
