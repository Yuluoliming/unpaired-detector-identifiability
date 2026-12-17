import numpy as np

def counts(name, e1, e2, p1, p2, m, win):
    n = e1.size
    eta = (np.abs(e1) < 2.4) & (np.abs(e2) < 2.4)
    pt = (p1 > 3.5) & (p2 > 3.5)
    sel = eta & pt
    inwin = sel & (m > win[0]) & (m < win[1])
    print("%-10s n=%7d both|eta|<2.4=%7d (%.3f) both pt>3.5=%7d eta&pt=%6d inwin=%6d" % (
        name, n, int(eta.sum()), eta.mean(), int(pt.sum()), int(sel.sum()), int(inwin.sum())))

z = np.load("D:/otus_program_data/otus_fastsim/priors/fsr_v1/psi2s_fsr_v1.npz")
counts("psi2s FSR", z["eta1"], z["eta2"], z["pt1"], z["pt2"], z["m"], (3.50, 4.05))
d = np.load(r"D:\otus_program_data\dimuon_anchor\zpriors\dimuon_zprior.npz")
counts("psi2s no", d["psi2s__eta1"], d["psi2s__eta2"], d["psi2s__pt1"], d["psi2s__pt2"], d["psi2s__m"], (3.50, 4.05))
u = np.load("D:/otus_program_data/otus_fastsim/priors/ups1s_v1.npz")
counts("ups1s E5", u["eta1"], u["eta2"], u["pt1"], u["pt2"], u["m"], (9.10, 9.86))
counts("ups1s zpr", d["ups1s__eta1"], d["ups1s__eta2"], d["ups1s__pt1"], d["ups1s__pt2"], d["ups1s__m"], (9.10, 9.86))
