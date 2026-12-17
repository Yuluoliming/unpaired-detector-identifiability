import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bg_layer as B
z = np.load(B.CACHE)
for res in ("Z", "J"):
    c, win, lo, hi, x = B.masks(res)
    ctrl = lo | hi
    print("==", res, "nbins", c.size, "win", int(win.sum()), "ctrl", int(ctrl.sum()))
    for i, cell in enumerate(B.SETUP[res]["cells"]):
        f = z["f_" + res][i]; os_h = z["os_" + res][i]; ss_h = z["ss_" + res][i]
        d, s = os_h[0], ss_h[0]
        u = B.solve_k(x, d, s, f, ctrl)[0]
        print("%s %2d  f: full %.3f win %.4f ctrl %.5f | SS win %6d ctrl %7d | OS win %8d ctrl %9d | k %.3f %+.3f ns %.3e"
              % (res, cell, f.sum(), f[win].sum(), f[ctrl].sum(), s[win].sum(), s[ctrl].sum(),
                 d[win].sum(), d[ctrl].sum(), u[1], u[2], u[0]))
