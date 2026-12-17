# -*- coding: utf-8 -*-
"""REV3 auxiliary checks that were not in the main rule list (kept separate from rev3.py)."""
import sys

sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import rev3 as R

rev3main = R.main


def aux():
    emit = print
    import os
    p = lambda *a: os.path.join(R.ROOT, *a)
    zf = R.load(p("_audit", "FND5p", "S2_z.json"))
    jf = R.load(p("_audit", "FND5p", "S3_jpsi.json"))
    R.N_Z = {int(k): float(v["N2"]) for k, v in zf["data"]["cell_class_counts"].items()}
    cen = {int(k): v for k, v in jf["central"].items() if k.isdigit()}
    R.N_J2 = {k: float(v["N2"]["sig"]) for k, v in cen.items()}
    R.BS_J2 = {k: float(v["N2"]["bs"]) for k, v in cen.items()}
    R.N_Jall = {k: float(v["all"]["sig"]) for k, v in cen.items()}
    R.BS_Jall = {k: float(v["all"]["bs"]) for k, v in cen.items()}
    R.BLK = {
        "A-Z": R.Block(p("studies", "FSH1", "S2_Z.json"), None),
        "A-J": R.Block(p("studies", "FSH1", "S2_J.json"), None),
        "A-Y": R.Block(p("studies", "FSH1", "S2_Y.json"), None),
        "B-Z merged": R.Block(p("studies", "FSH2", "S2_Z.json"), "merged"),
        "B-Z split": R.Block(p("studies", "FSH2", "S2_Z.json"), "split"),
        "B-J merged": R.Block(p("studies", "FSH2", "S2_J.json"), "merged"),
    }
    sig = R.prior12()
    for ps in (0.5, 2.0):
        r = R.scenario(z_blocks=("A-Z",), with_j=True, jwhich="A-J", prior_scale=ps)
        s = R.prior12(ps)
        Ft = np.linalg.inv(r[2][0]) - np.diag(1.0 / s ** 2)
        W = np.diag(s) @ Ft @ np.diag(s)
        lam = np.linalg.eigvalsh(0.5 * (W + W.T))
        rhoi = 1.0 / np.sqrt(1.0 + np.clip(lam, 0.0, None))
        lab = np.diag(W).copy()
        k0 = r[0][1]
        emit_eigs(ps, rhoi, lab, k0, r)
    # prior (sigma_dg1 / sigma_dg0)^2
    emit("prior ratio sigma_dg1/sigma_dg0 = {} , square = {}".format(sig[10] / sig[4], (sig[10] / sig[4]) ** 2))


def emit_eigs(ps, rhoi, lab, k0, r):
    print("AUX prior x{} n(<0.5)={} n(>0.9)={} sorted={}".format(
        ps, int((rhoi < 0.5).sum()), int((rhoi > 0.9).sum()),
        " ".join("{:.3f}".format(x) for x in np.sort(rhoi))))
    print("AUX prior x{} diag-rho(k=2): ".format(ps) + " ".join(
        "{}={:.3f}".format(n, r[2][1][i]) for i, n in enumerate(R.NAMES12)))


if __name__ == "__main__":
    aux()
