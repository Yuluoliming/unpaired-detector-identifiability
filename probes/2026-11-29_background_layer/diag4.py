import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import bg_layer as B, bg_fitlayer as F
a = np.load(F.OUTN)
keys = ("xc","dc","fc","sc","xw","dw","fw","sw","s0")
r = {k: a["%s_%d_%s" % ("Z", 4, k)] for k in keys}
s1 = F.fit(r, N_m0=r["dw"].sum()*0.9)
print("call1 u", np.array2string(s1["u"], precision=4))
s2 = F.fit(r, N_m0=float(s1["u"][0]))
print("call2 u", np.array2string(s2["u"], precision=4), "t", s2["u"][1]/s2["u"][0])
d = json.load(open(F.OUTJ))
print("json Z4 fit:", json.dumps(d["Z"]["4"]["fit"], indent=1))
