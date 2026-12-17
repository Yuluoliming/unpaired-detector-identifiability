import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import bg_layer as B, bg_fitlayer as F
a = np.load(F.OUTN)
keys = ("xc","dc","fc","sc","xw","dw","fw","sw","s0")
for res, cell in (("Z",4),("Z",8),("Z",19),("J",3)):
    r = {k: a["%s_%d_%s" % (res, cell, k)] for k in keys}
    N0 = r["dw"].sum()*0.9
    A, y, nc = F.design(r, N0)
    scale = np.array([N0, r["fc"].sum()*N0, 1.0, 1.0])
    As = A*scale[None,:]
    w = 1.0/np.clip(y,1.0,None); w[nc] = 1.0/max(y[nc],1.0)
    sw = np.sqrt(w)
    us, *_ = np.linalg.lstsq(As*sw[:,None], y*sw, rcond=None)
    u = us*scale
    pred = A@u; pull = (y-pred)*sw
    C = np.linalg.inv((As*sw[:,None]).T@(As*sw[:,None]))
    C = C*np.outer(scale, scale)
    Jb = np.array([0.0,0.0,r["sw"].sum(),(r["xw"]*r["sw"]).sum()])
    print(res, cell, "cond %.1e | N_m %.3e+-%.0f N_c %.3e (t %.2f) k %.2f %+.3f | ctrl chi2 %.0f | win pull %+.1f | prior pull %+.1f | chi2/ndf %.1f | B %.0f +- %.0f"
          % (np.linalg.cond(As*sw[:,None]), u[0], np.sqrt(C[0,0]), u[1], u[1]/(r["fc"].sum()*u[0]), u[2], u[3],
             np.sum(pull[:nc]**2), pull[nc], pull[nc+1], np.sum(pull**2)/(len(y)-4),
             u[2]*Jb[2]+u[3]*Jb[3], np.sqrt(Jb@C@Jb)))
