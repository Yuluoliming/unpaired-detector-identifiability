# -*- coding: utf-8 -*-
import json, os, sys, time
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\src"))
sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code"))
import numpy as np
import t8a_u6_compare as cmp
from otus_fastsim.closure.compare import peak_width

V7 = json.load(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T8a-r", "V7_closure_%s.json"), "r", encoding="utf-8")) if False else None

def alpha_n(state):
    if state == "ups1s":
        sh = json.load(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T8a", "U4_shape_ups1s.json")))
        return float(sh["fit"]["alpha"]), float(sh["fit"]["n"])
    v = json.load(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T8a-r", "V2_alpha_n.json")))
    fin = v["states"][state]["final"]
    return float(fin["alpha"]), float(fin["n"])

def case_of(state):
    j = json.load(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T8a-r", "V7_closure_%s.json" % state), encoding="utf-8"))
    key = [k for k in j["cases"] if k.startswith("conia_") and k.endswith(("v7nominal", "nos50"))]
    return j["cases"][key[0]] if key else None

files = {
 "jpsi": ("chain_o_conia_jpsi.npz", "chain_e_jpsi_v7_nominal_nominal.npz", []),
 "psi2s": ("chain_o_conia_psi2s.npz", "chain_e_psi2s_v7_nominal_nominal.npz", [16]),
 "ups1s": ("chain_o_conia_ups1s.npz", "chain_e_ups1s_nominal_nominal_nominal.npz", [1,6,11,16]),
}
for state, (of, ef, drops) in files.items():
    t0=time.time()
    creg = cmp.CHAIN_REGION[state]
    o = cmp.load_chain(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure",of), creg)
    e = cmp.load_chain(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure",ef), creg)
    n_events = int(max(o["ei"].max(), e["ei"].max()) + 1)
    sel = [c for c in cmp.cells_of(creg) if c not in set(drops)]
    alpha, nn = alpha_n(state)
    t1=time.time()
    co,s2o = cmp.hist_one(o, creg, sel, None)
    ce,s2e = cmp.hist_one(e, creg, sel, None)
    fo = cmp.fit_one(co, s2o, state, alpha, nn, None)
    fe = cmp.fit_one(ce, s2e, state, alpha, nn, None)
    mo,so = peak_width(fo, creg); me,se = peak_width(fe, creg)
    rel_mu = 100*(me-mo)/mo; rel_sig = 100*(se-so)/so
    ref = case_of(state)
    print(state, "n_events=",n_events, "alpha=",alpha,"n=",nn)
    print("  O mu/sig %.6f %.6f  E %.6f %.6f  rel_mu %.6f rel_sig %.6f  (V7 %.6f / %.6f)" % (
        mo,so,me,se,rel_mu,rel_sig, ref["merged"]["rel_mu_pct"], ref["merged"]["rel_sigma_pct"]))
    print("  chi2ndf O/E %.3f %.3f converged %s %s  fit_s=%.2f total_s=%.2f" % (
        fo.chi2_ndf, fe.chi2_ndf, fo.converged, fe.converged, time.time()-t1, time.time()-t0))
