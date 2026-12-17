# -*- coding: utf-8 -*-
"""REV13 debugging aid: per-bin counts of a sample against the used mask."""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

import rev13_lib as L


def counts(samp, theta, cell_list, n_classes, window):
    n = int(samp["n"])
    q = samp["q"]
    r = samp["r"]
    pt = samp["pt_gen"]
    eta_r = samp["eta_reco"]
    phi_r = samp["phi_reco"]
    rp = L.corrected_residual(theta, pt, samp["eta_gen"], samp["phi_gen"], q, r, samp["center"])
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        cpt = pt / (1.0 + rp)
    mu_ok = (r > -1.5) & (rp > -1.0)
    ok = mu_ok[:n] & mu_ok[n:]
    ok &= (np.abs(eta_r[:n]) < 2.4) & (np.abs(eta_r[n:]) < 2.4)
    asg = L.cells_module().assign(cpt[:n], eta_r[:n], cpt[n:], eta_r[n:])
    lut = L.cell_lookup(cell_list)
    pos = np.full(n, -1, dtype=np.int64)
    vc = asg["valid"]
    pos[vc] = lut[asg["cell"][vc]]
    ok &= pos >= 0
    first_is_pos = q[:n] > 0
    phi_pos = np.where(first_is_pos, phi_r[:n], phi_r[n:])
    kphi = L.phi_index(phi_pos)
    if n_classes == 1:
        cls = np.zeros(n, dtype=np.int64)
    else:
        ep = np.where(first_is_pos, eta_r[:n], eta_r[n:])
        en = np.where(first_is_pos, eta_r[n:], eta_r[:n])
        cls = 2 * np.where(np.abs(ep) < 1.2, 0, 1) + np.where(np.abs(en) < 1.2, 0, 1)
    mass = L.pair_mass(cpt[:n], eta_r[:n], phi_r[:n], cpt[n:], eta_r[n:], phi_r[n:])
    ok &= L.in_window(mass, window)
    nb = len(cell_list) * 12 * n_classes
    b = (pos * 12 + kphi) * n_classes + cls
    return np.bincount(b[ok], minlength=nb), ok, pos, kphi, cls


def main():
    pe = os.path.join(L.INPUTS, "pe_S_d_g0_3_11")
    tk = np.load(os.path.join(pe, "task.npz"), allow_pickle=False)
    used_Z = np.asarray(tk["used_Z"], bool)
    used_J = np.asarray(tk["used_J"], bool)
    th = np.asarray(tk["theta_star"], float)
    tk.close()

    print("=== small sample: Z ===")
    d = L.load_sample(os.path.join(pe, "data_Z.npz"))
    cnt, ok, pos, kphi, cls = counts(d, th, L.Z_CELLS, L.Z_CLASSES, L.MASS_WINDOW["Z"])
    print("pairs kept", int(ok.sum()), "of", d["n"])
    print("used bins:", int(used_Z.sum()), " counts in used bins: min", int(cnt[used_Z].min()),
          "median", float(np.median(cnt[used_Z])), "max", int(cnt[used_Z].max()))
    bad = np.where(used_Z & (cnt < 50))[0]
    print("used bins with < 50 pairs:", len(bad), bad[:20])
    for b in bad[:6]:
        cp, ph, cl = np.unravel_index(b, (len(L.Z_CELLS), 12, L.Z_CLASSES))
        print("   bin %d -> cellpos %d (cell %d), phibin %d, class %d, count %d"
              % (b, cp, L.Z_CELLS[cp], ph, cl, cnt[b]))
    zc = cnt.reshape(len(L.Z_CELLS), 12, L.Z_CLASSES)
    print("counts by cell:", [(L.Z_CELLS[i], int(zc[i].sum())) for i in range(len(L.Z_CELLS))])
    print("counts by class:", [int(zc[:, :, c].sum()) for c in range(L.Z_CLASSES)])
    print("used bins per class:", [int(np.sum(used_Z.reshape(len(L.Z_CELLS), 12, L.Z_CLASSES)[:, :, c]))
                                   for c in range(L.Z_CLASSES)])
    del d

    print("=== small sample: J ===")
    d = L.load_sample(os.path.join(pe, "data_J.npz"))
    cnt, ok, pos, kphi, cls = counts(d, th, L.J_CELLS, L.J_CLASSES, L.MASS_WINDOW["J"])
    print("pairs kept", int(ok.sum()), "of", d["n"])
    print("used bins:", int(used_J.sum()), " min", int(cnt[used_J].min()), " median",
          float(np.median(cnt[used_J])), " max", int(cnt[used_J].max()))
    jc = cnt.reshape(len(L.J_CELLS), 12, 1)
    print("counts by cell:", [(L.J_CELLS[i], int(jc[i].sum())) for i in range(len(L.J_CELLS))])
    print("used cells (cellpos):", sorted(set(np.where(used_J.reshape(len(L.J_CELLS), 12))[0].tolist())))
    del d

    print("=== model Z (of the same PE) : counts vs used mask ===")
    d = L.load_sample(os.path.join(pe, "model_Z.npz"))
    cnt, ok, pos, kphi, cls = counts(d, np.zeros(12), L.Z_CELLS, L.Z_CLASSES, L.MASS_WINDOW["Z"])
    tot = float(d["n"])
    exp_small = cnt * (38518.0 / tot)
    print("model pairs kept", int(ok.sum()), "of", int(tot))
    print("used bins", int(used_Z.sum()), " model counts in used bins min", int(cnt[used_Z].min()),
          " expected-at-38518 min %.1f" % exp_small[used_Z].min())
    print("bins with expected >= 100 at 38518:", int(np.sum(exp_small >= 100.0)),
          " of which used:", int(np.sum((exp_small >= 100.0) & used_Z)),
          " used but expected < 100:", int(np.sum(used_Z & (exp_small < 100.0))))
    o = np.argsort(exp_small)[::-1]
    print("top 20 bins by expected count (bin, expected, used):",
          [(int(b), round(float(exp_small[b]), 1), bool(used_Z[b])) for b in o[:20]])
    del d


if __name__ == "__main__":
    main()
