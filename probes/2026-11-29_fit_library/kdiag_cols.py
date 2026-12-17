# -*- coding: utf-8 -*-
import glob
import numpy as np
p = sorted(glob.glob("D:/otus_program_data/ZTG1-r/part_*.bin"))[0]
a = np.fromfile(p, dtype=np.float32).reshape(-1, 22)
print("file", p, "rows", a.shape[0])
m, pt1, eta1, phi1, pt2, eta2, phi2 = a[:, 0], a[:, 3], a[:, 4], a[:, 5], a[:, 7], a[:, 8], a[:, 9]
print("m column: mean %.3f var %.3f min %.2f max %.2f" % (m.mean(), m.var(), m.min(), m.max()))
print("pt1 mean %.2f  pt2 mean %.2f  eta1 mean %.2f eta2 mean %.2f" % (pt1.mean(), pt2.mean(), eta1.mean(), eta2.mean()))
M = 0.1056583755
E1 = np.sqrt(pt1.astype(np.float64) ** 2 * np.cosh(eta1) ** 2 + M * M)
E2 = np.sqrt(pt2.astype(np.float64) ** 2 * np.cosh(eta2) ** 2 + M * M)
pz1 = pt1 * np.sinh(eta1)
pz2 = pt2 * np.sinh(eta2)
mm = np.sqrt(np.maximum(2 * M * M + 2 * (E1 * E2 - pt1 * pt2 * np.cos(phi1 - phi2) - pz1 * pz2), 0))
d = mm - m
print("computed - column: mean %.4f  rms %.4f  max|d| %.4f" % (d.mean(), d.std(), np.abs(d).max()))
w = (m > 81) & (m < 101)
print("column in window: n %d mean %.4f var %.4f" % (w.sum(), m[w].mean(), m[w].var()))
print("boson mass column (m_boson, idx 11): mean %.3f var %.3f" % (a[:, 11].mean(), a[:, 11].var()))
