
import json, os, sys, time
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\src")); sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code"))
import numpy as np, t8a_u6_compare as cmp
from otus_fastsim.closure.compare import peak_width
v = json.load(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify","T8a-r","V2_alpha_n.json")))
fin = v["states"]["psi2s"]["final"]
print("V2 final:", json.dumps(fin))
print("V2 data_tables sigma keys:", list(v["data_tables"]["psi2s"].keys())[:10])
j = json.load(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify","T8a-r","V7_closure_psi2s.json"), encoding="utf-8"))
case = j["cases"]["conia_psi2s_v7nominal"]
po, pe = case["merged"]["params_O"], case["merged"]["params_E"]
print("case paramsO", po); print("case paramsE", pe)
o = cmp.load_chain(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure","chain_o_conia_psi2s.npz"), "psi2s")
e = cmp.load_chain(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure","chain_e_psi2s_v7_nominal_nominal.npz"), "psi2s")
sel = [c for c in cmp.cells_of("psi2s") if c != 16]
co,s2o = cmp.hist_one(o,"psi2s",sel,None); ce,s2e = cmp.hist_one(e,"psi2s",sel,None)
print("counts sum O/E", co.sum(), ce.sum(), "entries in sel O/E", int(np.isin(o["gb"]//550, sel).sum()), int(np.isin(e["gb"]//550, sel).sum()))
alpha=float(fin["alpha"]); nn=float(fin["n"])
for tag, cc, ss in (("O",co,s2o),("E",ce,s2e)):
    t=time.time()
    f0 = cmp.fit_one(cc, ss, "psi2s", alpha, nn, None)
    print(tag,"free fit params", [float(x) for x in f0.params], "obj", f0.objective, "chi2ndf", f0.chi2_ndf, "conv", f0.converged, "s=%.2f"%(time.time()-t))
    seed = po if tag=="O" else pe
    f1 = cmp.fit_one(cc, ss, "psi2s", alpha, nn, np.asarray(seed,float))
    print(tag,"seeded fit params", [float(x) for x in f1.params], "obj", f1.objective, "chi2ndf", f1.chi2_ndf, "conv", f1.converged)
