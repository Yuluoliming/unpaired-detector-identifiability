import os, sys
import numpy as np
sys.path.insert(0, r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code")
import t4b_g4_common as C
FSRD = os.path.join(r"D:\otus_program_data\otus_fastsim\priors", "fsr_v1")
ZP = r"D:\otus_program_data\dimuon_anchor\zpriors\dimuon_zprior.npz"

def acc(p):
    return ((p["pt1"] > 3.5) & (p["pt2"] > 3.5) & (np.abs(p["eta1"]) < 2.4) & (np.abs(p["eta2"]) < 2.4))

for state in ("jpsi", "psi2s"):
    no = C.load_npz_prior(ZP, state)
    fs = C.load_npz_prior(os.path.join(FSRD, "%s_fsr_v1.npz" % state), state)
    spec = C.REGIONS[state]
    sn = C.smear_prior(no, 20261106); sf = C.smear_prior(fs, 20261106)
    kn = C.kinematics(no, sn); kf = C.kinematics(fs, sf)
    an, af = acc(no), acc(fs)
    print("===", state, "n", no["n"], fs["n"], "| accept", an.sum(), af.sum())
    for ieta in range(4):
        row = []
        for ipt in range(1, 5):
            mn = (kn["ieta"] == ieta) & (kn["ipt"] == ipt) & an
            mf = (kf["ieta"] == ieta) & (kf["ipt"] == ipt) & af
            row.append((int(mn.sum()), int(mf.sum())))
        print("  e%d" % ieta, row)
    # m_ref example
    for ieta, ipt in ((3,1),(0,1)):
        mn = (kn["ieta"]==ieta)&(kn["ipt"]==ipt)&an
        v = kn["m_reco"][mn]
        if v.size:
            q16, q50, q84 = np.percentile(v, [16,50,84])
            print("  cell e%dp%d noFSR n=%d median=%.4f sigma68=%.4f" % (ieta, ipt, v.size, q50, 0.5*(q84-q16)))
