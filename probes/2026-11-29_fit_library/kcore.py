"""Is the J/psi window-mean pT pattern a peak shift or a shape effect?  Data side only.

The wide window (2.95 to 3.25) mean per cell rises by 1.1 MeV from ipt 2 to ipt 3 in the data while the
model rises by 3.3 MeV, and the fit leaves residuals of +0.4 to -2.5 MeV that alternate with ipt.
This probe measures the data's mean in a narrow core around the pole (|m - 3.0969| < 40 and < 60 MeV),
background subtracted with the same k0, k1 the data fit used, and compares it with the wide-window mean.

Run before looking: P1 the core mean keeps the same ipt ordering as the wide-window mean (0.6);
P2 the ipt split of the core mean is within 0.3 MeV of the wide-window split (0.5);
P3 the background-subtracted core mean differs from the raw core mean by less than the wide-window
   background shift (0.6).
"""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "probes", "2026-11-29_background_layer"),
                os.path.join(ROOT, "task_book", "G3_payload"),
                os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src")]
import kfit as KF
import bg_layer as BL

MRES = KF.MRES["J"]

def moments(h, sel, mres):
    n = float(h[0][sel].sum())
    s1 = float(h[1][sel].sum())
    return n, (mres + s1 / n if n > 0 else np.nan)

def main():
    z = np.load(os.path.join(os.path.dirname(BL.__file__), "cache.npz"))
    _, win, lo, hi, x = BL.masks("J")
    sol = json.load(open(os.path.join(HERE, "data_fit_floor_J_v5.json"), encoding="utf-8"))
    par = np.array(sol["par"], float)
    theta, Lr, per = KF.unpack(par, "J")
    cells = KF.CELLS["J"]
    out = {"cells": [], "core": {}, "predictions": {}}
    print("cell  ieta ipt   wide_mean   core40_bg   core60_bg   core40_raw   k0      k1     f_bg")
    wide, c40, c60, raw40 = [], [], [], []
    for i, cell in enumerate(cells):
        o, s = z["os_J"][i], z["ss_J"][i]
        n0, m0 = moments(o, win, MRES)
        wide.append(m0)
        k0, k1 = per[cell][2], per[cell][3]
        res = {"cell": int(cell), "wide_mean": m0, "k0": float(k0), "k1": float(k1)}
        for R, store in ((0.04, c40), (0.06, c60)):
            sel = win & (np.abs(x) < R)
            n_o, s1_o = float(o[0][sel].sum()), float(o[1][sel].sum())
            n_s, s1_s = float(s[0][sel].sum()), float(s[1][sel].sum())
            bg_n = float((k0 + k1 * x[sel]) @ s[0][sel])
            bg_s1 = float((k0 + k1 * x[sel]) @ s[1][sel])
            n_sig = n_o - bg_n
            m_sig = MRES + (s1_o - bg_s1) / n_sig
            store.append(m_sig)
            res["core%d" % int(R * 1e3)] = {"n_os": n_o, "n_bg": bg_n, "n_sig": n_sig,
                                            "mean_bg_sub": m_sig, "mean_raw": MRES + s1_o / n_o}
            if R == 0.04:
                raw40.append(MRES + s1_o / n_o)
                res["f_bg_core"] = bg_n / n_o
        res["wide_background_shift"] = wide[-1] - c40[-1]
        out["cells"].append(res)
    wide, c40, c60, raw40 = map(np.array, (wide, c40, c60, raw40))
    for j, cell in enumerate(cells):
        r = out["cells"][j]
        print("%3d   %d    %d   %.5f   %.5f   %.5f   %.5f   %5.2f  %+6.3f  %.3f"
              % (cell, (cell - 1) // 5, (cell - 1) % 5 + 1, wide[j], c40[j], c60[j], raw40[j],
                 r["k0"], r["k1"], r["f_bg_core"]))
    ipt = np.array([(int(c) - 1) % 5 + 1 for c in cells])
    split_w = wide[ipt == 3].mean() - wide[ipt == 2].mean()
    split_c = c40[ipt == 3].mean() - c40[ipt == 2].mean()
    out["splits"] = {"wide_ipt3_minus_ipt2_MeV": 1e3 * split_w,
                     "core40_ipt3_minus_ipt2_MeV": 1e3 * split_c,
                     "core60_ipt3_minus_ipt2_MeV": 1e3 * (c60[ipt == 3].mean() - c60[ipt == 2].mean()),
                     "raw40_ipt3_minus_ipt2_MeV": 1e3 * (raw40[ipt == 3].mean() - raw40[ipt == 2].mean())}
    d = c40 - wide
    out["splits"]["core_minus_wide_per_cell_MeV"] = (1e3 * d).tolist()
    out["predictions"]["P1"] = bool(np.all(np.sign(c40 - c40.mean()) == np.sign(wide - wide.mean())))
    out["predictions"]["P2"] = bool(abs(1e3 * (split_c - split_w)) < 0.3)
    out["predictions"]["P3"] = bool(np.all(np.abs(raw40 - c40) < np.abs(wide - c40) + 1e-9))
    print("split ipt3-ipt2: wide %+0.3f  core40 %+0.3f  core60 %+0.3f  raw40 %+0.3f MeV"
          % (1e3 * split_w, 1e3 * split_c, 1e3 * (c60[ipt == 3].mean() - c60[ipt == 2].mean()),
             1e3 * (raw40[ipt == 3].mean() - raw40[ipt == 2].mean())))
    print("core40 - wide per cell (MeV):", np.round(1e3 * d, 2))
    print("P1", out["predictions"]["P1"], "P2", out["predictions"]["P2"], "P3", out["predictions"]["P3"])
    json.dump(out, open(os.path.join(HERE, "kcore.json"), "w"), indent=1)
    print("wrote kcore.json")

if __name__ == "__main__":
    main()