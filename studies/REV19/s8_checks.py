"""REV19: the numbers that go into the report, all read back from what is on disk."""
import os, sys
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np

from rev19_common import (OUT, E_LO, E_HI, E_PT, NB_LO, NB_HI, NB_PT, NB_Y, NB_YT,
                          NB_DP, NB_EH)

g = np.load(os.path.join(OUT, "groups.npz"))
h = np.load(os.path.join(OUT, "data_hist.npz"))
f = np.load(os.path.join(OUT, "fit.npz"))
w4 = np.load(os.path.join(OUT, "w0.npz"))
t = np.load(os.path.join(OUT, "tables.npz"))
a = np.load(os.path.join(OUT, "answers.npz"))

print("--- counts")
for k in ("n_model", "n_inwin", "n_above", "n_above_inwin", "n_groups_all", "n_groups_kept"):
    print("  %-14s %d" % (k, int(g[k])))
print("  groups with no PT bin (among the %d kept): %d"
      % (int(g["n_groups_kept"]), int((g["ipt"] >= NB_PT).sum())))
print("--- data")
for k in ("n_data", "sum_v", "sum_v2", "n_d85", "sum_v85", "n_dsq", "sum_vsq", "dpt_ok"):
    print("  %-10s %.10g" % (k, float(h[k])))
print("  d_lo non-zero bins: %s" % np.array2string(np.where(h["d_lo"] != 0)[0]))
print("  d_hi non-zero bins: %s" % np.array2string(np.where(h["d_hi"] != 0)[0]))
print("  valid (|y|,pT) bins: %d ; per |y| %s"
      % (int((h["d_pt"] > 300).sum()), [int((h["d_pt"][j] > 300).sum()) for j in range(NB_Y)]))
print("--- fit")
print("  free e1 %d bins %s" % (int(((E_LO[1:] <= 14) & (h["d_lo"] > 0)).sum()),
                                np.array2string(np.where((E_LO[1:] <= 14) & (h["d_lo"] > 0))[0])))
print("  free e2 %d bins %s" % (int(((E_HI[1:] <= 20) & (h["d_hi"] > 0)).sum()),
                                np.array2string(np.where((E_HI[1:] <= 20) & (h["d_hi"] > 0))[0])))
print("  passes %d ; last change %.6e" % (int(f["passes"]), float(f["last_change"])))
print("  par:")
for j in range(NB_Y):
    print("    %d  %+.8f  %+.8f  %+.8f" % (j, a["par"][j, 0], a["par"][j, 1], a["par"][j, 2]))
print("  e1 =", np.array2string(a["e1"], precision=8))
print("  e2 =", np.array2string(a["e2"], precision=8))
ok = (h["d_pt"] > 300) & (f["m_pt"] > 0)
print("  m_pt>0 on all valid bins: %s" % bool(ok.sum() == (h["d_pt"] > 300).sum()))
rr = np.log(h["d_pt"][ok] / f["m_pt"][ok])
print("  ln(d_pt/m_pt): rms %.4f ; max|.| %.4f ; sum(d_pt) %.6g ; sum(m_pt) %.6g"
      % (float(np.std(rr)), float(np.max(np.abs(rr))),
         float(h["d_pt"][ok].sum()), float(f["m_pt"][ok].sum())))
print("--- nodes and w0")
print("  yc =", np.array2string(a["yc"], precision=10))
print("  w0 sum %.10e ; rows with w0>0 %d ; fit rows %d"
      % (float(a["w0_sum"]), int((w4["w0"] > 0).sum()), int(w4["fitm"].sum())))
print("--- tables")
print("  rounds %d ; last move %.6e" % (int(a["rake_rounds"]), float(t["last_move"])))
print("  T1 zeros %d of %d ; T2 zeros %d of %d"
      % (int((a["T1"] == 0).sum()), a["T1"].size, int((a["T2"] == 0).sum()), a["T2"].size))
print("  data-filled T1 bins %d ; data-filled T2 bins %d ; T2 ok bins %d"
      % (int((h["g1"] > 0).sum()), int((h["g2"] > 0).sum()),
         int(((h["g2"] >= 100) & (t["m2"] > 0)).sum())))
fl1, fl2 = h["g1"] > 0, h["g2"] > 0
r1 = np.abs(t["p1"][fl1] / h["g1"][fl1] - 1)
r2 = np.abs(t["p2"][fl2] / h["g2"][fl2] - 1)
print("  weighted model vs data: T1 max %.3e median %.3e ; T2 max %.3e median %.3e"
      % (float(r1.max()), float(np.median(r1)), float(r2.max()), float(np.median(r2))))
i_worst = np.where(fl2)[0][np.argmax(r2)]
print("  the T2 bin with the largest deviation: flat index %d -> (dphi bin %d, |eta| bin %d),"
      " g2 = %.4f, m2 = %.6g, T2 = %.6f"
      % (i_worst, i_worst // NB_EH, i_worst % NB_EH, float(h["g2"][i_worst]),
         float(t["m2"][i_worst]), float(a["T2"].reshape(-1)[i_worst])))
print("--- weights")
print("  w sum %.10e ; w0 sum %.10e ; ratio %.10f"
      % (float(a["w_sum"]), float(a["w0_sum"]), float(a["w_sum"]) / float(a["w0_sum"])))
print("  w over the fit rows = %.10e ; the data sum above the steps = %.10e ; ratio %.6f"
      % (float(w4["w0"][w4["fitm"]].sum() * 0), 0.0, 0.0))
wm = w4["w0"] * a["T1"].reshape(-1)[w4["t1"].astype(np.int64)] \
    * a["T2"].reshape(-1)[w4["t2"].astype(np.int64)]
print("  recomputed w: sum %.10e ; over fit rows %.10e ; data sum %.10e"
      % (float(wm.sum()), float(wm[w4["fitm"]].sum()), float(h["sum_vsq"])))
print("  w_first sum %.10e ; max %.6e ; non-finite %d"
      % (float(a["w_first"].sum()), float(a["w_first"].max()),
         int((~np.isfinite(a["w_first"])).sum())))
print("--- files")
for fn in sorted(os.listdir(OUT)):
    print("  %-34s %12d" % (fn, os.path.getsize(os.path.join(OUT, fn))))
