"""Step 3: the spectrum fit of section 5.6 on the real groups and data histograms."""
import sys, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import impl as I

OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\REV21"
t0 = time.time()
g = np.load(OUT + r"\groups.npz")
ds = np.load(OUT + r"\data_side.npz")
d_lo = ds["d_lo"]; d_hi = ds["d_hi"]; d_pt = ds["d_pt"]; v_pt = ds["v_pt"]

free1 = (I.E_LO[1:] <= 14.0) & (d_lo > 0)
free2 = (I.E_HI[1:] <= 20.0) & (d_hi > 0)
print("free e1 bins:", [int(i) for i in np.nonzero(free1)[0]], " count", int(free1.sum()))
print("free e2 bins:", [int(i) for i in np.nonzero(free2)[0]], " count", int(free2.sum()))
valid = d_pt > 300
print("valid (|y|,pT) bins per |y| row:", [int(np.sum(valid[j])) for j in range(I.N_Y)])
print("total valid bins", int(valid.sum()), " (each |y| bin needs >= 5)")

f = I.fit_spectrum(g["B"], g["xg"], g["iy"], g["ilo"], g["ihi"], g["ipt"],
                   d_lo, d_hi, d_pt, v_pt, maxiter=3000, tol=1e-6)
print("passes", f["passes"], "last change", repr(f["change"]))
print("last u1max %.3e u2max %.3e stepmax %.3e" % (f["u1max"], f["u2max"], f["stepmax"]))
print("par:\n", np.array2string(f["par"], precision=8))
print("e1:", np.array2string(f["e1"], precision=8))
print("e2:", np.array2string(f["e2"], precision=8))

# final closure at convergence
sg = f["par"][g["iy"]]
W = g["B"] * np.exp(I.curve_L(g["xg"], sg[:, 0], sg[:, 1], sg[:, 2])) * f["e1"][g["ilo"]] * f["e2"][g["ihi"]]
s1 = np.bincount(g["ilo"], weights=W, minlength=I.N_LO)
s2 = np.bincount(g["ihi"], weights=W, minlength=I.N_HI)
print("closure on the free e1 bins: max |s1/d_lo - 1| =",
      float(np.max(np.abs(s1[free1] / d_lo[free1] - 1))))
print("closure on the free e2 bins: max |s2/d_hi - 1| =",
      float(np.max(np.abs(s2[free2] / d_hi[free2] - 1))))
has = g["ipt"] >= 0
mpt = np.bincount(g["iy"][has] * I.N_PT + g["ipt"][has], weights=W[has],
                  minlength=I.N_Y * I.N_PT).reshape(I.N_Y, I.N_PT)
print("closure on the valid bins: max |m_pt/d_pt - 1| =",
      float(np.max(np.abs(mpt[valid] / d_pt[valid] - 1))))
print("r.m.s. of ln(d_pt/m_pt) on valid bins =",
      float(np.sqrt(np.mean(np.log(d_pt[valid] / mpt[valid]) ** 2))))

np.savez(OUT + r"\fit.npz", par=f["par"], e1=f["e1"], e2=f["e2"],
         fit_passes=np.array(float(f["passes"])), change=np.array(f["change"]),
         free1=free1, free2=free2)
print("elapsed %.1f s" % (time.time() - t0))
