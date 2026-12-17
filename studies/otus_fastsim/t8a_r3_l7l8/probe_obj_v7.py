
import json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\src")); sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code"))
import numpy as np, t8a_u6_compare as cmp
import otus_fastsim.anchors.fit as af
v = json.load(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify","T8a-r","V2_alpha_n.json")))
fin = v["states"]["psi2s"]["final"]; alpha=float(fin["alpha"]); nn=float(fin["n"])
j = json.load(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify","T8a-r","V7_closure_psi2s.json"), encoding="utf-8"))
case = j["cases"]["conia_psi2s_v7nominal"]
o = cmp.load_chain(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure","chain_o_conia_psi2s.npz"), "psi2s")
sel = [c for c in cmp.cells_of("psi2s") if c != 16]
co,s2o = cmp.hist_one(o,"psi2s",sel,None)
lo,hi,width = af.WINDOWS["psi2s"]
x = af.bin_centers(lo,hi,width); xs = x
ys = co.sum(0); vs = s2o.sum(0)
x0 = float(np.mean(xs))
shape = af._make_shape("cb","psi2s",alpha,nn,x0); bkg, nb = af._make_bkg("quadratic",x0)
def model(p): return p[0]*shape(xs,p[1],p[2])+bkg(xs,*p[3:])
obj, ws, kind = af._weighted_objective(ys, vs, model, "pearson")
print("weights for pearson:", ws, kind)
for name,p in (("v7", np.asarray(case["merged"]["params_O"],float)),
               ("mine", np.asarray([2198.3935526782443,3.686143886556003,0.03324689530527199,15.124394870965643,-54.708117563034946,-0.04209126706650203],float))):
    print(name,"obj=",float(obj(p)))
lo_b = [0.0, lo, 0.0005, 0.0, -np.inf, -np.inf]; hi_b=[np.inf,hi,40.0,np.inf,np.inf,np.inf]
res = af._minimise(obj, np.asarray(case["merged"]["params_O"],float), list(zip(lo_b,hi_b)), 20000)
print("v7-seeded reopt params", [float(x) for x in res.x], "obj", float(res.fun), "success", res.success)
