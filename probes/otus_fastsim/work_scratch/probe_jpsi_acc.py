import numpy as np
paths = {
 "fsr": "D:/otus_program_data/otus_fastsim/priors/fsr_v1/jpsi_fsr_v1.npz",
 "nofsr": r"D:\otus_program_data\dimuon_anchor\zpriors\dimuon_zprior.npz",
}
for name, p in paths.items():
    if name == "fsr":
        z = np.load(p); e1 = z["eta1"]; e2 = z["eta2"]; p1 = z["pt1"]; p2 = z["pt2"]
    else:
        z = np.load(p); e1 = z["jpsi__eta1"]; e2 = z["jpsi__eta2"]; p1 = z["jpsi__pt1"]; p2 = z["jpsi__pt2"]
    n = e1.size
    m_eta = (np.abs(e1) < 2.4) & (np.abs(e2) < 2.4)
    m_pt = (p1 > 3.5) & (p2 > 3.5)
    print(name, "n", n, "both|eta|<2.4", int(m_eta.sum()), "%.4f" % (m_eta.mean()),
          "both pt>3.5", int(m_pt.sum()), "eta&pt", int((m_eta & m_pt).sum()),
          "eta&pt&Mwin", int(((m_eta & m_pt) & ((z["m"] if name=="fsr" else z["jpsi__m"]) > 2.60) & ((z["m"] if name=="fsr" else z["jpsi__m"]) < 3.55)).sum()))
