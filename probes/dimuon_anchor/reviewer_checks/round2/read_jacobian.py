"""Read the project's saved Jacobian as plain arrays (allow_pickle=False), check Fisher arithmetic."""
import sys
import numpy as np

d = np.load(sys.argv[1], allow_pickle=False)
print("keys", d.files, {k: d[k].shape for k in d.files})
J = None
for k in d.files:
    if d[k].ndim == 2 and d[k].shape[1] == 4:
        J = d[k]; print("J from", k)
th = np.array([0.0090, 3.3e-4, 3.0e-4, 1.0e-4])
names = ["a0", "b", "s_eta", "s_phi"]
w = None
for k in d.files:
    if d[k].ndim == 1 and d[k].shape[0] == J.shape[0]:
        w = d[k]; print("w from", k, "MeV min/median/max", w.min() * 1e3, np.median(w) * 1e3, w.max() * 1e3)
C = (0.01 * w) ** 2
F = (J.T / C) @ J
ev, V = np.linalg.eigh(F)
print("abs units: eigen sd", 1 / np.sqrt(ev))
print("weakest composition", dict(zip(names, np.round(V[:, 0], 4))))
cov = np.linalg.inv(F)
print("marginal sd abs", np.sqrt(np.diag(cov)))
print("marginal / theta0 %", np.round(100 * np.sqrt(np.diag(cov)) / th, 3))
print("bound: |v_phi|*eigen_sd/theta0 % =", 100 * abs(V[3, 0]) / np.sqrt(ev[0]) / th[3])
Jn = J * th / w[:, None]
print("corr of normalized columns\n", np.round(np.corrcoef(Jn.T), 3))
print("normalized cond", np.linalg.cond(Jn))
print("per-cell dlnw/dlnth (phi, eta) percent ", np.round(100 * Jn[:, 3], 3), np.round(100 * Jn[:, 2], 3))
print("per-cell dlnw/dlnth (a0, b)", np.round(Jn[:, 0], 3), np.round(Jn[:, 1], 3))
