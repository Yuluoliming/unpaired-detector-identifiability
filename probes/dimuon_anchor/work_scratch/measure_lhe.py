import gzip
import numpy as np

path = "/home/ahrixmarin/hep/mg5_runs/z_smoke/Events/run_01/unweighted_events.lhe.gz"
masses = []
with gzip.open(path, "rt", errors="ignore") as f:
    in_ev = False
    mus = []
    for line in f:
        if line.startswith("<event>"):
            in_ev, mus = True, []
            continue
        if line.startswith("</event>"):
            if len(mus) == 2:
                (px1, py1, pz1, e1), (px2, py2, pz2, e2) = mus
                m2 = ((e1 + e2) ** 2 - (px1 + px2) ** 2
                      - (py1 + py2) ** 2 - (pz1 + pz2) ** 2)
                if m2 > 0:
                    masses.append(m2 ** 0.5)
            in_ev = False
            continue
        if in_ev:
            p = line.split()
            if len(p) >= 10 and abs(int(p[0])) == 13:
                mus.append((float(p[6]), float(p[7]), float(p[8]), float(p[9])))
a = np.array(masses)
print(f"LHE parton level (MG5, before shower): n={a.size}")
print(f"  median={np.median(a):.4f}  mean={a.mean():.4f}")
print(f"  16/50/84: {np.percentile(a,16):.3f} / {np.median(a):.3f} / {np.percentile(a,84):.3f}")
print(f"  fraction below 88 GeV: {(a<88).mean():.4f}")
