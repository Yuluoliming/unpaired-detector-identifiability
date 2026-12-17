# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): does a weight in R cure the rows of the charge statistic?

d_shift_anatomy.py: with the new Z truth (PYTHIA 8 alone) in place of the old pool the fit's d moves by about
-10 statistical errors, through the rows of Q, and weights in (pair pT, |y|) or the signed cos(theta) do not
remove it.  d_shift_anatomy3.py: what differs is R = (pT_f - pT_b) / (pT_f + pT_b), f the muon on the pair's side.
r_on_data.py: the data's R is close to the old pool's.

Here the new sample is weighted to the old pool at generator level, first in (pair pT, |y|), then also in
(pair pT, |y|, R), with no charge and no mass in the weight, and passed through the kernel again.  The old pool
plays the data: if R is the cause, the Q rows stop pulling.  What stays is then the line shape (mean-mass rows).

Written before looking (2026-11-28, 04:52):
 A1  with the weight in (pair pT, |y|, R) the part of the shift of d that comes through the Q rows is below 3
     statistical errors in both groups (it is -10.5 and -10.2 without).  Probability 0.6.
 A2  the part of the shift of a of the barrel that comes through the Q rows falls from -8.1 to below 2 in
     absolute value.  Probability 0.6.
 A3  the mean-mass rows keep pulling a of the barrel by between -22 and -16 statistical errors.  Probability 0.7.

usage: python -B d_shift_anatomy4.py     (GPU)
"""
import glob
import json
import os
import sys

import numpy as np

os.environ.setdefault("G3FIT3_GPU_RNG", "torch")
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "task_book", "G3_payload"))
sys.path.insert(0, HERE)
import g3fit3 as G3  # noqa: E402
import g3fit3_gpu as GG  # noqa: E402
import d_shift_anatomy as A  # noqa: E402

PARS, PARTS, STAT = A.PARS, A.PARTS, A.STAT
QT = np.array([0.0, 5.0, 10.0, 20.0, 40.0, 80.0, 1e9])
YB = np.array([0.0, 0.8, 1.6, 2.4])
NR = 12


def with_r(pool, g):
    n = pool["n"]
    pt, eta, phi = pool["gpt"].astype(np.float64), pool["eta"].astype(np.float64), pool["phi"].astype(np.float64)
    pz = (pt * np.sinh(eta))[:n] + (pt * np.sinh(eta))[n:]
    first = (eta[:n] - eta[n:]) * np.sign(pz) > 0
    g["R"] = np.where(first, pt[:n] - pt[n:], pt[n:] - pt[:n]) / (pt[:n] + pt[n:])
    return g


def weights_r(ref, new, w_new):
    """(share of ref) / (weighted share of new) in bins of (pair pT, |y|, R); the R edges are the quantiles of
    ref inside each (pair pT, |y|) bin."""
    out = np.ones(new["R"].size)
    iq = lambda g: np.clip(np.searchsorted(QT, g["ptll"], side="right") - 1, 0, len(QT) - 2)
    iy = lambda g: np.clip(np.searchsorted(YB, g["absy"], side="right") - 1, 0, len(YB) - 2)
    qr, yr, qn, yn = iq(ref), iy(ref), iq(new), iy(new)
    for a in range(len(QT) - 1):
        for b in range(len(YB) - 1):
            kr, kn = ref["sel"] & (qr == a) & (yr == b), (qn == a) & (yn == b)
            ks = kn & new["sel"]
            if kr.sum() < 2000 or ks.sum() < 2000:
                continue
            edges = np.quantile(ref["R"][kr], np.linspace(0, 1, NR + 1)[1:-1])
            hr = np.bincount(np.searchsorted(edges, ref["R"][kr]), minlength=NR).astype(np.float64)
            hn = np.bincount(np.searchsorted(edges, new["R"][ks]), weights=w_new[ks], minlength=NR)
            ratio = np.where(hn > 0, (hr / hr.sum()) / np.where(hn > 0, hn / hn.sum(), 1.0), 1.0)
            out[kn] = ratio[np.searchsorted(edges, new["R"][kn])]
    return out


def main():
    GG.setup()
    cfg = np.load(os.path.join(PARTS, "config_D.npz"), allow_pickle=True)
    used = cfg["used_Z"]
    proj = cfg["Ainv"] @ cfg["J"].T @ np.linalg.inv(cfg["C"])
    nz = 3 * int(used.sum())
    err_stat = np.sqrt(np.diag(cfg["V_stat"]))
    old = G3.load_pool_z(os.path.join(PARTS, "pool_Z.npz"))
    files = sorted(glob.glob("D:/otus_program_data/ZTG1/part_*.bin"))[:12]
    a = np.concatenate([np.fromfile(p, dtype=np.float32).reshape(-1, 16) for p in files])
    cat = lambda i, j: np.concatenate([a[:, i], a[:, j]])
    new = {"n": int(a.shape[0]), "q": (A.CHARGE_FROM_COLUMN * cat(6, 10)).astype(np.int8), "pt": cat(3, 7).astype(np.float32),
           "gpt": cat(3, 7).astype(np.float64), "eta": cat(4, 8).astype(np.float32), "phi": cat(5, 9).astype(np.float32)}
    del a
    go, gn = with_r(old, A.gen(old)), with_r(new, A.gen(new))
    pt_edges = np.concatenate([[0.0], np.quantile(go["ptll"][go["sel"]], np.linspace(0, 1, 13)[1:-1]), [1e9]])
    w1 = A.ratio_weights(go, gn, np.ones(new["n"]), ("ptll", "absy"), (pt_edges, A.Y_EDGES))
    w3 = w1 * weights_r(go, gn, w1)
    res = {"weights_pt_y_R": {"min": float(w3.min()), "max": float(w3.max()), "effective_share": float(w3.sum() ** 2 / (w3 * w3).sum() / w3.size)},
           "generator_level": {}}
    for name, g, w in (("old_pool", go, None), ("new", gn, None), ("new_weighted_pt_y", gn, w1), ("new_weighted_pt_y_R", gn, w3)):
        r = A.gen_readings(g, w)
        ww = np.ones(g["R"].size) if w is None else w
        r["R"] = A.wmean(g["R"][g["sel"]], ww[g["sel"]])[0]
        res["generator_level"][name] = r
        print("%-22s R %+.5f ; Q by class (1e-4/GeV): " % (name, r["R"]) + "  ".join("%+.3f±%.3f" % tuple(r["Q_by_class_1e4_per_GeV"][c]) for c in A.CLS)
              + " ; A_FB %+.4f" % r["afb"]["all"][0])
    print("weights:", json.dumps(res["weights_pt_y_R"]))
    sets = {"old": A.sums_of(old, [74170001], 16), "new": A.sums_of(new, [74170011], 2), "new_w_pt_y": A.sums_of(new, [74170011], 2, weights=w1),
            "new_w_pt_y_R": A.sums_of(new, [74170011], 2, weights=w3)}
    st = {k: G3.stats3("Z", v)[0] for k, v in sets.items()}
    bins = np.nonzero(used)[0]
    stat_of_row = np.tile(np.arange(3), bins.size)
    res["shift_in_statistical_errors"] = {}
    print("\n%-9s | %28s | %28s | %28s" % ("par", "no weight: total (mean, var, Q)", "pT, |y|", "pT, |y|, R"))
    for i, p in enumerate(PARS):
        row = {}
        for k in ("new", "new_w_pt_y", "new_w_pt_y_R"):
            d = np.zeros(cfg["J"].shape[0])
            d[:nz] = (st[k] - st["old"])[used].reshape(-1)
            c = -(proj[i, :nz] * d[:nz]) / err_stat[i]
            row[k] = {"total": float(c.sum()), **{STAT[s]: float(c[stat_of_row == s].sum()) for s in range(3)}}
        res["shift_in_statistical_errors"][p] = row
        print("%-9s | " % p + " | ".join("%+6.1f (%+6.1f %+5.1f %+6.1f)" % (row[k]["total"], row[k]["mean mass"], row[k]["variance"], row[k]["Q"])
                                         for k in ("new", "new_w_pt_y", "new_w_pt_y_R")))
    with open(os.path.join(HERE, "d_shift_anatomy4.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
