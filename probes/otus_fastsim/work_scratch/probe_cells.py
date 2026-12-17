import numpy as np
ETA = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
PT = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0])

def cell(eta1, eta2, pt1, pt2):
    abseta = 0.5 * (np.abs(eta1) + np.abs(eta2))
    apt = 0.5 * (pt1 + pt2)
    ie = np.clip(np.searchsorted(ETA, abseta, side="right") - 1, 0, 3)
    ip = np.clip(np.searchsorted(PT, apt, side="right") - 1, 0, 4)
    return ie, ip

def report(name, f, cols, win):
    z = np.load(f)
    e1, e2, p1, p2, m = z[cols[0]], z[cols[1]], z[cols[2]], z[cols[3]], z[cols[4]]
    acc = (np.abs(e1) < 2.4) & (np.abs(e2) < 2.4) & (p1 > 3.5) & (p2 > 3.5) & (m > win[0]) & (m < win[1])
    ie, ip = cell(e1[acc], e2[acc], p1[acc], p2[acc])
    print(name, "accepted in window:", int(acc.sum()))
    grid = np.zeros((4,5), int)
    for a,b in zip(ie, ip): grid[a,b] += 1
    print("ieta\\ipt  " + "  ".join("%6d"%i for i in range(5)))
    for a in range(4):
        print("%9d  "%a + "  ".join("%6d"%v for v in grid[a]))
    print("  >=500 cells:", int((grid[:,1:4] >= 500).sum()), "of 12; ipt4:", grid[:,4].tolist())

d = r"D:\\otus_program_data\\dimuon_anchor\\zpriors\\dimuon_zprior.npz"
report("jpsi noFSR", d, ("jpsi__eta1","jpsi__eta2","jpsi__pt1","jpsi__pt2","jpsi__m"), (2.60,3.55))
report("psi2s noFSR", d, ("psi2s__eta1","psi2s__eta2","psi2s__pt1","psi2s__pt2","psi2s__m"), (3.50,4.05))
report("ups1s E5", "D:/otus_program_data/otus_fastsim/priors/ups1s_v1.npz", ("eta1","eta2","pt1","pt2","m"), (9.10,9.86))
report("ups1s zprior", d, ("ups1s__eta1","ups1s__eta2","ups1s__pt1","ups1s__pt2","ups1s__m"), (9.10,9.86))
