# -*- coding: utf-8 -*-
import sys, os, json, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
P = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for region in ("jpsi","psi2s","ups1s","z"):
    d = os.path.join(P,"work","truth","embed_v1",region)
    files = sorted(os.listdir(d))
    print("==",region,len(files),"files; first:",files[:2])
    f0 = os.path.join(d, [f for f in files if f.endswith("__nominal.npz")][0])
    z = np.load(f0)
    print(" file",os.path.basename(f0),"keys",z.files)
    print(" n",z["weight"].size,"w range",float(z["weight"].min()),float(z["weight"].max()),
          "wsum",float(z["weight"].sum()),"cells",np.unique(z["cell"])[:20])
    pt = z["pt1"]+0 if True else None
    # onia pt
    import numpy as np
    px=z["pt1"]*np.cos(z["phi1"])+z["pt2"]*np.cos(z["phi2"])
    pyy=z["pt1"]*np.sin(z["phi1"])+z["pt2"]*np.sin(z["phi2"])
    opt=np.hypot(px,pyy)
    print(" onia_pt quantiles",[round(float(q),3) for q in np.quantile(opt,[0,.5,.99,1])])
