import numpy as np, os
def mass(d):
    mu = 0.1056583755
    e1 = np.sqrt(d["pt1"]**2*np.cosh(d["eta1"])**2 + mu**2)
    e2 = np.sqrt(d["pt2"]**2*np.cosh(d["eta2"])**2 + mu**2)
    px = d["pt1"]*np.cos(d["phi1"]) + d["pt2"]*np.cos(d["phi2"])
    py = d["pt1"]*np.sin(d["phi1"]) + d["pt2"]*np.sin(d["phi2"])
    pz = d["pt1"]*np.sinh(d["eta1"]) + d["pt2"]*np.sinh(d["eta2"])
    m2 = (e1+e2)**2 - px**2 - py**2 - pz**2
    return np.sqrt(np.maximum(m2, 0))
for reg, lab in (("jpsi","e0_p1"),("psi2s","e0_p1"),("ups1s","e0_p2"),("z","e0_p4")):
    path = os.path.join(r"D:\otus_program_data\otus_fastsim\truth", "embed_v1", reg, lab + "__nominal.npz")
    d = np.load(path)
    m = mass(d)
    print(reg, lab, "n", d["pt1"].size, "keys", list(d.keys()))
    print("  mass mean %.5f med %.5f p5 %.5f p95 %.5f" % (m.mean(), np.median(m), np.percentile(m,5), np.percentile(m,95)))
    if "m0" in d: print("  m0 mean %.4f range %.3f-%.3f" % (d["m0"].mean(), d["m0"].min(), d["m0"].max()))
    if "weight" in d:
        w = d["weight"]; print("  weight min %.3f max %.3f sum %.1f n_neg %d" % (w.min(), w.max(), w.sum(), np.count_nonzero(w<0)))
