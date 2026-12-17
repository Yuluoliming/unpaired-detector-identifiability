import numpy as np, glob, csv, itertools
M = 0.1056583755
def mcalc(pt1, e1, ph1, pt2, e2, ph2):
    px = pt1*np.cos(ph1) + pt2*np.cos(ph2)
    py = pt1*np.sin(ph1) + pt2*np.sin(ph2)
    pz = pt1*np.sinh(e1) + pt2*np.sinh(e2)
    E = np.sqrt(pt1**2*np.cosh(e1)**2 + M**2) + np.sqrt(pt2**2*np.cosh(e2)**2 + M**2)
    return np.sqrt(np.maximum(E**2 - px**2 - py**2 - pz**2, 0.0))

def read_raw(st, limit=None):
    fs = sorted(glob.glob(f"D:/otus_program_data/otus_fastsim/priors/fsr_v1/raw/{st}/*.csv"))
    rows, bad = [], 0
    for fp in fs:
        with open(fp) as f:
            rd = csv.reader(f)
            hdr = next(rd)
            for row in rd:
                if len(row) != 15:
                    bad += 1; continue
                try:
                    rows.append([float(x) for x in row[1:]])
                except ValueError:
                    bad += 1
    return np.asarray(rows), bad, hdr, len(fs)

for st in ["jpsi", "psi2s"]:
    a, bad, hdr, nf = read_raw(st)
    print("==", st, "files", nf, "rows", len(a), "bad", bad)
    mm = mcalc(a[:,3], a[:,4], a[:,5], a[:,7], a[:,8], a[:,9])
    d = mm - a[:,0]
    print(" m", np.percentile(a[:,0], [0,1,50,99,100]).round(4))
    print(" mcalc", np.percentile(mm, [0,1,50,99,100]).round(4))
    print(" diff percentiles", np.percentile(d, [0.1,1,50,99,99.9]).round(4), "frac|d|<1e-3", float(np.mean(np.abs(d)<1e-3)))
    print(" y", np.percentile(a[:,2], [0,1,50,99,100]).round(2), " eta1", np.percentile(a[:,4], [0,50,100]).round(2), " pt1", np.percentile(a[:,3], [0,50,100]).round(2))
    print(" q uniques", np.unique(a[:,6]), np.unique(a[:,11]), "n_gamma mean", a[:,13].mean().round(3))
    # permutation search on subsample
    idx = np.random.default_rng(0).choice(len(a), size=min(3000,len(a)), replace=False)
    sub = a[idx]
    names = ["pt1","eta1","phi1","pt2","eta2","phi2"]
    best = []
    ref = sub[:,0]
    for perm in itertools.permutations(range(6)):
        p = sub[:, [3+perm[0],3+perm[1],3+perm[2],7+perm[3],7+perm[4],7+perm[5]]]
        mc = mcalc(p[:,0],p[:,1],p[:,2],p[:,3],p[:,4],p[:,5])
        score = np.median(np.abs(mc-ref))
        best.append((score, perm))
    best.sort()
    for score, perm in best[:5]:
        print("  perm", [names[i] for i in perm], "med|diff|", round(float(score),5))
