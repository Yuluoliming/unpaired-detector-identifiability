"""Consistency checks on the final numbers (no new arithmetic, only checks)."""
import sys, json, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import impl as I

OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\REV21"
t0 = time.time()
ds = np.load(OUT + r"\data_side.npz")
tab = np.load(OUT + r"\tables.npz")
w = np.load(OUT + r"\row_w.npy")
w0 = np.load(OUT + r"\row_w0.npy")
inwin = np.load(OUT + r"\row_inwin.npy")
t1 = np.load(OUT + r"\row_t1.npy")
t2 = np.load(OUT + r"\row_t2.npy")
fit = np.load(OUT + r"\fit.npz")
T1 = tab["T1"]; T2 = tab["T2"]
g1 = ds["g1"]; g2 = ds["g2"]

print("sum over fit rows of w =", repr(float(np.sum(w[inwin]))))
print("sum over fit rows of w0*T1*T2 (recomputed) =", repr(float(np.sum((w0 * T1.ravel()[t1] * T2.ravel()[t2])[inwin]))))
print("sum of g1 =", repr(float(g1.sum())), " (g1 = max(data sum,0) per T1 bin)")
print("sum of w over all rows =", repr(float(w.sum())))
print("sum of w0 over all rows =", repr(float(w0.sum())))

print()
print("T1 bins with g1>0:", int(np.sum(g1 > 0)),
      " of them with T1==0:", int(np.sum((g1 > 0) & (T1.ravel() == 0))))
print("T1 bins with g1==0:", int(np.sum(g1 == 0)),
      " of them with T1!=0:", int(np.sum((g1 == 0) & (T1.ravel() != 0))))
print("T2 bins with g2>=100:", int(np.sum(g2 >= 100)), " with T2==0:", int(np.sum(T2 == 0)))
print("T2 range %.6g .. %.6g ; T1 (nonzero) range %.6g .. %.6g"
      % (T2.min(), T2.max(), T1[T1 > 0].min(), T1.max()))

print()
print("DP bins of the data (clipped) and their data sums, from dphi_s:")
idp = ds["idp"]; ieh = ds["ieh"]; above = ds["above"]; v = ds["v"]
for b in range(I.N_DP):
    s = np.sum(v[above & (idp == b)])
    if b >= 9:
        print("  DP bin %2d [%5.2f,%5.2f): data sum %12.4f  g2 total %12.4f" % (b, I.DP[b], I.DP[b + 1], s,
              float(np.sum(g2.reshape(I.N_DP, I.N_EH)[b]))))
print("EH bins of the data, g2 summed over DP bins:")
for b in range(I.N_EH):
    print("  EH bin %d [%.1f,%.1f): g2 sum %12.4f" % (b, I.EH[b], I.EH[b + 1],
                                                     float(np.sum(g2.reshape(I.N_DP, I.N_EH)[:, b]))))

print()
print("model rows: number with w>0 in T1 bins where T1==0:", int(np.sum((w == 0) & (w0 > 0))))
print("w_first: sum", repr(float(tab["w_first"].sum())), " nonzero", int(np.sum(tab["w_first"] != 0)))
print("dphi_s_first: min %.6g max %.6g mean %.6g"
      % (float(ds["dphi_s"][:200000].min()), float(ds["dphi_s"][:200000].max()),
         float(ds["dphi_s"][:200000].mean())))
print("elapsed %.1f s" % (time.time() - t0))
