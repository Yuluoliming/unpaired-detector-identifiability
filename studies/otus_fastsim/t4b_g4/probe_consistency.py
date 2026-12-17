import numpy as np, glob, csv
M = 0.1056583755
def mcalc(pt1, e1, ph1, pt2, e2, ph2):
    px = pt1*np.cos(ph1) + pt2*np.cos(ph2)
    py = pt1*np.sin(ph1) + pt2*np.sin(ph2)
    pz = pt1*np.sinh(e1) + pt2*np.sinh(e2)
    E = np.sqrt(pt1**2*np.cosh(e1)**2 + M**2) + np.sqrt(pt2**2*np.cosh(e2)**2 + M**2)
    return np.sqrt(np.maximum(E**2 - px**2 - py**2 - pz**2, 0.0))

d = np.load("D:/otus_program_data/dimuon_anchor/zpriors/dimuon_zprior.npz")
for p in ["jpsi", "psi2s", "ups1s"]:
    m = d[p+"__m"]
    mc = mcalc(d[p+"__pt1"], d[p+"__eta1"], d[p+"__phi1"], d[p+"__pt2"], d[p+"__eta2"], d[p+"__phi2"])
    print(p, "n", len(m), "m", np.percentile(m, [0,1,50,99,100]).round(3), "mcalc", np.percentile(mc, [0,1,50,99,100]).round(3), "med|diff|", np.median(np.abs(mc-m)).round(4))
    print("   eta1", np.percentile(d[p+"__eta1"], [0,1,50,99,100]).round(2), "pt1", np.percentile(d[p+"__pt1"], [0,1,50,99,100]).round(2), "y", np.percentile(d[p+"__y"], [0,1,50,99,100]).round(2))
u = np.load("D:/otus_program_data/otus_fastsim/priors/ups1s_v1.npz")
print("keys sample", sorted(u.files)[:6])
m = u["ups1s__m"]; mc = mcalc(u["ups1s__pt1"], u["ups1s__eta1"], u["ups1s__phi1"], u["ups1s__pt2"], u["ups1s__eta2"], u["ups1s__phi2"])
print("ups1s_v1 n", len(m), "m", np.percentile(m, [0,1,50,99,100]).round(3), "mcalc", np.percentile(mc, [0,1,50,99,100]).round(3), "med|diff|", np.median(np.abs(mc-m)).round(4))
print("   eta1", np.percentile(u["ups1s__eta1"], [0,1,50,99,100]).round(2), "pt1", np.percentile(u["ups1s__pt1"], [0,1,50,99,100]).round(2), "y", np.percentile(u["ups1s__y"], [0,1,50,99,100]).round(2))
for st in ["jpsi", "psi2s"]:
    fs = sorted(glob.glob(f"D:/otus_program_data/otus_fastsim/priors/fsr_v1/raw/{st}/*.csv"))
    print(st, "files", len(fs))
    if not fs: continue
    rows = []
    hdr = None
    for fp in fs:
        with open(fp) as f:
            rd = csv.reader(f); hdr = next(rd)
            for row in rd: rows.append([float(x) for x in row[1:]])
    a = np.asarray(rows)
    mm = mcalc(a[:,3], a[:,4], a[:,5], a[:,7], a[:,8], a[:,9])
    print("  hdr", hdr[1:], "n", len(a))
    print("  m", np.percentile(a[:,0], [0,1,50,99,100]).round(3), "mcalc", np.percentile(mm, [0,1,50,99,100]).round(3), "med|diff|", np.median(np.abs(mm-a[:,0])).round(4))
    print("  eta1", np.percentile(a[:,4], [0,1,50,99,100]).round(2), "pt1", np.percentile(a[:,3], [0,1,50,99,100]).round(2), "y", np.percentile(a[:,2], [0,1,50,99,100]).round(2))
    print("  q1 unique", np.unique(a[:,6]), "q2 unique", np.unique(a[:,11]), "m_onium", np.percentile(a[:,12], [0,50,100]).round(3))
