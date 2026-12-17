import os, sys, json
import numpy as np
sys.path.insert(0, r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code")
import t4b_g4_common as C

FSRD = os.path.join(r"D:\otus_program_data\otus_fastsim\priors", "fsr_v1")
ZP = r"D:\otus_program_data\dimuon_anchor\zpriors\dimuon_zprior.npz"
SEED = 20261106

def coarse(spec, step):
    e = spec["m_edges"]
    lo, hi = float(e[0]), float(e[-1])
    n = int(round((hi - lo) / step))
    edges = lo + step * np.arange(n + 1)
    edges[-1] = hi
    return dict(m_edges=edges, fit=spec["fit"], sb=spec["sb"], natural=spec.get("natural", 0.0))

def run(no, fsr, spec, tag):
    m1 = C.histogram_1d(no, spec); m2 = C.histogram_1d(fsr, spec)
    fa = C.fit_model_a(m1, spec, tag); fb = C.fit_model_b(m1, spec, tag)
    ga = C.fit_model_a(m2, spec, tag); gb = C.fit_model_b(m2, spec, tag)
    print("%s nwin %.0f/%.0f" % (tag, C.n_window(m1, spec), C.n_window(m2, spec)))
    for lbl, f0, f1 in (("A", fa, ga), ("B", fb, gb)):
        if f0.get("converged") and f1.get("converged"):
            d = C.relative(f1, f0, "mu"); s = C.relative(f1, f0, "sigma")
            print("  model%s mu %.6f +- %.6f vs %.6f +- %.6f | dmu/mu %.4f%% +- %.4f%% | dsig/sig %.4f%% +- %.4f%%"
                  % (lbl, f1["mu"], f1["mu_err"], f0["mu"], f0["mu_err"], 100*d["value"], 100*d["err"],
                     100*s["value"], 100*s["err"]))
        else:
            print("  model%s NOT converged: noFSR=%s FSR=%s" % (lbl, f0.get("error") or f0.get("converged"), f1.get("error") or f1.get("converged")))

for state in ("jpsi", "psi2s"):
    spec = C.REGIONS[state]
    no = C.load_npz_prior(ZP, state)
    fp = os.path.join(FSRD, "%s_fsr_v1.npz" % state)
    fs = C.load_npz_prior(fp, state)
    print("=== %s noFSR %d FSR %d ===" % (state, no["n"], fs["n"]))
    sn = C.smear_prior(no, SEED); kn = C.kinematics(no, sn)
    sf = C.smear_prior(fs, SEED); kf = C.kinematics(fs, sf)
    etaacc_n = (np.abs(no["eta1"]) < 2.4) & (np.abs(no["eta2"]) < 2.4)
    etaacc_f = (np.abs(fs["eta1"]) < 2.4) & (np.abs(fs["eta2"]) < 2.4)
    tr_n = (kn["ieta"] <= 3) & (kn["ipt"] >= 1) & (kn["ipt"] <= 3)
    tr_f = (kf["ieta"] <= 3) & (kf["ipt"] >= 1) & (kf["ipt"] <= 3)
    print("  eta_acc pairs noFSR %d FSR %d | train12 noFSR %d FSR %d | train12&etaacc noFSR %d FSR %d"
          % (etaacc_n.sum(), etaacc_f.sum(), tr_n.sum(), tr_f.sum(), (etaacc_n & tr_n).sum(), (etaacc_f & tr_f).sum()))
    step = 0.002 if state == "jpsi" else 0.004
    cs = coarse(spec, step)
    run(kn["m_reco"], kf["m_reco"], spec, state + " ALL (fine)")
    run(kn["m_reco"][tr_n], kf["m_reco"][tr_f], cs, state + " TRAIN12 pooled (coarse %.0f MeV)" % (step * 1000))
    run(kn["m_reco"][etaacc_n], kf["m_reco"][etaacc_f], spec, state + " ETAACC pooled (fine)")
    run(kn["m_reco"][etaacc_n & tr_n], kf["m_reco"][etaacc_f & tr_f], cs, state + " ETAACC&TRAIN12 pooled (coarse)")
