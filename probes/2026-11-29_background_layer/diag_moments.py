# -*- coding: utf-8 -*-
"""Which component of the toy's window mean scatters more than the prediction says?"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bg_joint as B
import bg_like as L

def one(rng, rec, res, N_m, N_c, k0, k1, a, s):
    xc, sc, fc, xw, sw, fw = rec["xc"], rec["sc"], rec["fc"], rec["xw"], rec["sw"], rec["fw"]
    m_res = B.MRES[res]
    kv_w = k0 + k1 * xw
    Sw = rng.poisson(np.clip(sw, 0, None)).astype(float)
    n_w = rng.poisson(np.clip(kv_w * Sw, 0, None))
    ctr = xw * B.HALF[res] + m_res
    m_w = np.repeat(ctr, n_w) + (rng.random(n_w.sum()) - 0.5) * B.WIDTH[res]
    n_s = rng.poisson(max(float(fw.sum()) * N_m, 0.0))
    m_s = (B.MM[res] + a) + np.sqrt(B.VM[res]) * s * rng.normal(size=n_s)
    allm = np.concatenate([m_s, m_w])
    return n_w.sum(), m_w, m_s, allm

def main():
    rng = np.random.default_rng(7)
    recs = B.load()
    for res, cells in (("J", (2, 12, 17)), ("Z", (4,))):
        rs = recs[res]
        for ic, rec in enumerate(rs):
            cell = rec["fit"]
            if rec["cell"] not in cells:
                continue
            t = cell
            nw, mw, ms, allm = [], [], [], []
            for _ in range(300):
                b, w, sg, al = one(rng, rec, res, t["N_m"], t["N_c"], t["k0"], t["k1"], B.A_TRUE[res], B.S_TRUE[res])
                nw.append(w.size); mw.append(w.mean() if w.size else np.nan)
                ms.append(sg.size); allm.append(al.mean())
            nw, mw, ms, allm = map(np.array, (nw, mw, ms, allm))
            N_mw = float(rec["fw"].sum()) * t["N_m"]
            m_m = B.MM[res] + B.A_TRUE[res]
            v_m = B.VM[res] * B.S_TRUE[res] ** 2
            p = L.predict(rec, N_mw, m_m, v_m, B.QM, t["k0"], t["k1"], m_res=B.MM[res])
            print("%s %d: n tot %.0f (sd %.1f vs sqrt n %.1f)  bkg count %.0f (sd %.1f)"
                  % (res, rec["cell"], allm.size * 0 + p["n"], allm.size and allm.std() * np.sqrt(allm.size), np.sqrt(p["n"]), nw.mean(), nw.std()))
            print("   window mean: emp sd %.3e  predicted sd %.3e  ratio %.2f" %
                  (allm.std(ddof=1), np.sqrt(p["var"] / p["n"]), allm.std(ddof=1) / np.sqrt(p["var"] / p["n"])))
            print("   bkg mean sd %.3e (uniform over window would be %.3e);  signal mean sd %.3e (expected %.3e)"
                  % (mw.std(ddof=1), 0.0866 / np.sqrt(nw.mean()), ms.std(ddof=1), np.sqrt(v_m) / np.sqrt(ms.mean())))
            print("   bkg count sd %.0f (poisson %.0f), FractionB %.3f; bkg contribution to mean sd %.3e"
                  % (nw.std(ddof=1), np.sqrt(nw.mean()), nw.mean() / p["n"],
                     nw.mean() / p["n"] * mw.std(ddof=1) / np.sqrt(nw.mean())))
main()
