import sys, numpy as np
sys.path.insert(0, r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code")
import t4b_g4_common as C

ZP = r"D:\otus_program_data\dimuon_anchor\zpriors\dimuon_zprior.npz"
UP = r"D:\otus_program_data\otus_fastsim\priors\ups1s_v1.npz"

def counts(p, label):
    ab = 0.5*(np.abs(p["eta1"])+np.abs(p["eta2"]))
    apt = 0.5*(p["pt1"]+p["pt2"])
    ie = np.clip(np.searchsorted(C.ETA_EDGES, ab, side="right")-1, 0, 3)
    ip = np.clip(np.searchsorted(C.PT_EDGES, apt, side="right")-1, 0, 4)
    print("==", label, "n=", p["n"])
    for ieta in range(4):
        row = []
        for ipt in range(5):
            m = (ie == ieta) & (ip == ipt)
            row.append(int(m.sum()))
        print("  e%d:" % ieta, row)
    # acceptance variants
    acc_eta = (np.abs(p["eta1"]) < 2.4) & (np.abs(p["eta2"]) < 2.4)
    acc_full = acc_eta & (p["pt1"] > 3.5) & (p["pt2"] > 3.5)
    print("  both |eta|<2.4:", int(acc_eta.sum()), " + both pt>3.5:", int(acc_full.sum()))
    for nm, sel in (("eta-acc", acc_eta), ("eta+pt-acc", acc_full)):
        sub = {k: (np.asarray(p[k])[sel] if isinstance(p[k], np.ndarray) else p[k]) for k in p}
        sub["n"] = int(sel.sum())
        ab2 = 0.5*(np.abs(sub["eta1"])+np.abs(sub["eta2"]))
        apt2 = 0.5*(sub["pt1"]+sub["pt2"])
        ie2 = np.clip(np.searchsorted(C.ETA_EDGES, ab2, side="right")-1, 0, 3)
        ip2 = np.clip(np.searchsorted(C.PT_EDGES, apt2, side="right")-1, 0, 4)
        print("  [%s] e0..e3 x p1..p4:" % nm)
        for ieta in range(4):
            print("    e%d:" % ieta, [int(((ie2==ieta)&(ip2==ipt)).sum()) for ipt in range(1,5)])

for st in ("jpsi","psi2s","ups1s"):
    p = C.load_npz_prior(ZP, st)
    if st == "ups1s":
        p2 = C.load_npz_prior(UP, "ups1s")
        p = C.concat_priors([p, p2])
    counts(p, st)
