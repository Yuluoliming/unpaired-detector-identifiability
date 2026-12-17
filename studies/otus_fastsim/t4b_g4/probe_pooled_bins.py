import os, sys
import numpy as np
sys.path.insert(0, r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code")
import t4b_g4_common as C

FSRD = os.path.join(r"D:\otus_program_data\otus_fastsim\priors", "fsr_v1")
ZP = r"D:\otus_program_data\dimuon_anchor\zpriors\dimuon_zprior.npz"
SEED = 20261106

def coarse(spec, step):
    e = spec["m_edges"]; lo, hi = float(e[0]), float(e[-1])
    edges = np.round(np.arange(lo, hi + 1e-9, step), 6)
    if edges[-1] < hi - 1e-9: edges = np.append(edges, hi)
    edges[-1] = hi
    return dict(m_edges=edges, fit=spec["fit"], sb=spec["sb"], natural=spec.get("natural", 0.0))

def fits(no, fs, spec, tag):
    m1 = C.histogram_1d(no, spec); m2 = C.histogram_1d(fs, spec)
    out = {}
    for lbl, fn in (("A", C.fit_model_a), ("B", C.fit_model_b)):
        f0 = fn(m1, spec, tag); f1 = fn(m2, spec, tag); out[lbl] = (f0, f1)
        if f0.get("converged") and f1.get("converged"):
            d = C.relative(f1, f0, "mu"); s = C.relative(f1, f0, "sigma")
            print("  %s %s nw %.0f/%.0f dmu/mu %.4f%%+-%.4f%% dsig/sig %.4f%%+-%.4f%%" % (tag, lbl, C.n_window(m1,spec), C.n_window(m2,spec), 100*d["value"], 100*d["err"], 100*s["value"], 100*s["err"]))
        else:
            print("  %s %s nw %.0f/%.0f NOT CONVERGED (%s | %s)" % (tag, lbl, C.n_window(m1,spec), C.n_window(m2,spec), f0.get("error"), f1.get("error")))

for state in ("jpsi","psi2s"):
    spec = C.REGIONS[state]
    no = C.load_npz_prior(ZP, state); fs = C.load_npz_prior(os.path.join(FSRD, "%s_fsr_v1.npz" % state), state)
    sn = C.smear_prior(no, SEED); kn = C.kinematics(no, sn)
    sf = C.smear_prior(fs, SEED); kf = C.kinematics(fs, sf)
    ea_n = (np.abs(no["eta1"])<2.4)&(np.abs(no["eta2"])<2.4); ea_f = (np.abs(fs["eta1"])<2.4)&(np.abs(fs["eta2"])<2.4)
    tr_n = (kn["ieta"]<=3)&(kn["ipt"]>=1)&(kn["ipt"]<=3); tr_f = (kf["ieta"]<=3)&(kf["ipt"]>=1)&(kf["ipt"]<=3)
    print("===", state)
    for step in (0.002, 0.005, 0.010):
        fits(kn["m_reco"][tr_n], kf["m_reco"][tr_f], coarse(spec, step), "train12 bin%.0fMeV" % (step*1000))
    for step in (0.002, 0.005):
        fits(kn["m_reco"][tr_n&ea_n], kf["m_reco"][tr_f&ea_f], coarse(spec, step), "train12+etaacc bin%.0fMeV" % (step*1000))
