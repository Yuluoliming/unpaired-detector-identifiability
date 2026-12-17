import sys, time, glob
sys.path.insert(0, r"C:\Users\AhrixMarin\Desktop\otus_program\studies\REV18")
from lib import *
t0 = time.time()
kj = json.load(open(KIT + r"\k_same_sign_per_cell.json"))
cells = [int(c) for c in kj["cells"]]; kv = [float(x) for x in kj["k"]]
kmap = np.zeros(20); sel = np.zeros(20, bool)
for c, k in zip(cells, kv):
    kmap[c] = k; sel[c] = True
print("cells", cells, "k", kv)
tT = np.zeros(NPT * NY); vT = np.zeros(NPT * NY); tU = np.zeros(NS * NH); vU = np.zeros(NS * NH)
cnt = {}
for tag, sub, sign in (("OS", "dimuon_pairs_v1", +1.0), ("SS", "dimuon_pairs_ss_v1", -1.0)):
    files = sorted(glob.glob(r"D:\otus_program_data\dimuon_anchor\datasets\%s\part-*.npz" % sub))
    nsel = 0
    for f in files:
        z = np.load(f)
        m = z["m"].astype(np.float64)
        ok = (z["nMuon"] == 2) & (m >= 81) & (m < 101)
        pt1 = z["pt1"][ok].astype(np.float64); eta1 = z["eta1"][ok].astype(np.float64)
        pt2 = z["pt2"][ok].astype(np.float64); eta2 = z["eta2"][ok].astype(np.float64)
        ptp = z["pt"][ok].astype(np.float64); yp = z["y"][ok].astype(np.float64)
        cell = cell_of(pt1, eta1, pt2, eta2)
        k = cell >= 0
        k &= np.where(cell >= 0, sel[np.clip(cell, 0, 19)], False)
        cell = cell[k]; ptp = ptp[k]; yp = np.abs(yp[k]); lo = np.minimum(pt1[k], pt2[k]); hi = np.maximum(pt1[k], pt2[k])
        nsel += len(cell)
        if sign > 0:
            w = np.ones(len(cell)); w2 = w
        else:
            w = kmap[cell]; w2 = w * w
        tb = cbin(ptp, T_PT) * NY + cbin(yp, T_Y)
        ub = cbin(lo, U_SOFT) * NH + cbin(hi, U_HARD)
        tT += sign * np.bincount(tb, weights=w, minlength=NPT * NY); vT += np.bincount(tb, weights=w2, minlength=NPT * NY)
        tU += sign * np.bincount(ub, weights=w, minlength=NS * NH); vU += np.bincount(ub, weights=w2, minlength=NS * NH)
    cnt[tag] = (len(files), nsel)
    print(tag, "files", len(files), "selected pairs", nsel, "%.1fs" % (time.time() - t0), flush=True)
np.savez(OUT + r"\data_step.npz", target_T=tT.reshape(NPT, NY), var_T=vT.reshape(NPT, NY), target_U=tU.reshape(NS, NH), var_U=vU.reshape(NS, NH),
         counts=np.array([cnt["OS"][0], cnt["OS"][1], cnt["SS"][0], cnt["SS"][1]]))
print("target_T sum %.2f, target_U sum %.2f" % (tT.sum(), tU.sum()))
print("min target_T %.2f min target_U %.2f" % (tT.min(), tU.min()))
