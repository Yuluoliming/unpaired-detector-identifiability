# -*- coding: utf-8 -*-
"""How much signal would have to leak into the Upsilon low control band to explain the measured OS/SS?"""
import json
import numpy as np

d = np.load("res_hist.npz")
os_rows, ss_rows = d["os_Ups1S"].astype(float), d["ss_Ups1S"].astype(float)
e = np.arange(8.55, 10.5501, 0.02)
c = 0.5 * (e[1:] + e[:-1])
win = (c >= 9.2103) & (c < 9.7103)
cl = (c >= 8.9603) & (c < 9.2103)
ch = (c > 9.7103) & (c <= 9.9603)
ctrl = cl | ch
out = {}
print("jit  k0      k1      chi2/ndf  S_win    B_win   S/B    os_lo   ss_lo   os/ss  f_needed")
for j in range(12):
    o, s = os_rows[j], ss_rows[j]
    A = np.vstack([s, c * s]).T
    w = 1.0 / np.clip(o, 1.0, None)
    sw = np.sqrt(w[ctrl])
    u = np.linalg.lstsq(A[ctrl] * sw[:, None], o[ctrl] * sw, rcond=None)[0]
    k0, k1 = float(u[0]), float(u[1])
    B = np.clip(k0 + k1 * c, 0.0, None) * s
    Sig = float(o[win].sum() - B[win].sum())
    Bw = float(B[win].sum())
    B_lo = float(B[cl].sum())
    os_lo, ss_lo = float(o[cl].sum()), float(s[cl].sum())
    f_need = (os_lo - B_lo) / max(Sig, 1e-9)
    chi2 = float((((o[ctrl] - B[ctrl]) ** 2) * w[ctrl]).sum()) / max(int(ctrl.sum()) - 2, 1)
    out[j] = dict(k0=k0, k1=k1, signal=Sig, b_win=Bw, ratio=os_lo / max(ss_lo, 1.0),
                  f_needed=f_need, chi2_ndf=chi2, os_lo=os_lo, ss_lo=ss_lo)
    print("%2d %8.4f %+8.4f %6.2f %8.0f %8.0f %6.2f %8.0f %8.0f %6.2f %+7.4f" % (
        j, k0, k1, chi2, Sig, Bw, Sig / max(Bw, 1e-9), os_lo, ss_lo, os_lo / max(ss_lo, 1.0), f_need))
json.dump(out, open("ups_leak_check.json", "w", encoding="utf-8"), indent=1)