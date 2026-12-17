# Probe: the three read-outs A, B, C of the curvature offset d on the full-simulation Z pairs (no data).
# A = charge statistic of the pairs whose lower pT is above the boundary, B = of the others,
# C = mean mass of the pairs with pT+ > pT- minus that of the pairs with pT+ < pT-.  Orientation only.
import importlib.util, json, sys
import numpy as np
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m; spec.loader.exec_module(m); return m
ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
z = load("zct1", ROOT + r"\task_book\ZCT1_payload\zct1.py")
z.T.utf8_stdio()
good, _, _ = z.load_good()
a, b = z.pairs_of(good)
m = z.mass(good, a, b)
two = good["nMuon"][a] == 2
first = good["reco_charge"][a] > 0
pick = lambda k: (np.where(first, good[k][a], good[k][b]).astype(float), np.where(first, good[k][b], good[k][a]).astype(float))
ptp, ptn = pick("reco_pt"); etp, etn = pick("reco_eta")
sel = two & (m > 70.0) & (m < 110.0)
print("simulated Z pairs, exactly two muons, 70-110 GeV:", int(sel.sum()))
u = 1.0 / ptp - 1.0 / ptn
lo = np.minimum(ptp, ptn)
bar_p, bar_n = np.abs(etp) < 1.2, np.abs(etn) < 1.2
for P in (20.0, 25.0):
    for cls, k in (("BB", bar_p & bar_n), ("EE", ~bar_p & ~bar_n)):
        out = []
        for name, w in (("A high", sel & k & (lo > P)), ("B low", sel & k & (lo <= P))):
            x = u[w]
            out.append("%s n %d d %+.2e +- %.1e" % (name, x.size, -22.5 * x.mean(), 22.5 * x.std() / np.sqrt(x.size)))
        w = sel & k & (m > 81.0) & (m < 101.0)
        dpt = ptp - ptn
        up, dn = w & (dpt > 0), w & (dpt < 0)
        R = m[up].mean() - m[dn].mean()
        eR = np.sqrt(m[up].var() / up.sum() + m[dn].var() / dn.sum())
        sens = (m[up] * dpt[up]).mean() / 90.0 - (m[dn] * dpt[dn]).mean() / 90.0
        out.append("C: R %+.4f +- %.4f GeV, in d %+.2e +- %.1e (n %d)" % (R, eR, R / sens, eR / sens, int(w.sum())))
        print("boundary %g | %s | " % (P, cls) + " | ".join(out))
