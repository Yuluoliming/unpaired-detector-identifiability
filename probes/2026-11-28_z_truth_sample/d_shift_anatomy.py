# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): why the curvature offset d moves when the model's Z truth is
replaced (kernel_pass_z.py: d of the barrel +1.07e-3, of the endcap +4.9e-3, 8 and 36 statistical errors).

Three parts.
 1  The shift of every parameter is linear in the difference of the statistics, so it is split exactly into
    the part carried by the mean-mass rows, the variance rows and the rows of the charge statistic
    Q = 1/pT(+) - 1/pT(-), and into the four classes (group of the positive muon, group of the negative muon).
 2  The two truth samples at generator level, no kernel: mean Q per class, and the forward-backward asymmetry
    in the Collins-Soper frame (sign of cos(theta) of the negative muon, the quark taken along the pair's pz).
 3  The new sample weighted to the old pool, first in (pair pT, |y|), then also in (|y|, signed cos(theta)),
    and passed through the kernel again: what is left of the shift.

The weights of part 3 are a diagnosis, not a proposal: they use quantities after radiation, and the old pool is
the generator level of reconstructed full-simulation events (so it also carries the selection).

Written before looking (2026-11-28, 04:22):
 D1  more than 80% of the shift of d comes through the rows of Q, in both groups.  Probability 0.8.
 D2  at generator level, new minus old, the mean Q of the class (endcap, endcap) is between -3.5e-4 and
     -1.0e-4 per GeV, and of (barrel, barrel) between -1.0e-4 and -2.0e-5 per GeV (what the shifts of d would
     need: -45 dQ / 2).  Probability 0.7.
 D3  the forward-backward asymmetry of the old pool is larger than that of the new sample by more than 3 of
     its errors (an on-shell weak mixing angle in the MadGraph card).  Probability 0.5.
 D4  the weights in (pair pT, |y|) remove less than half of the shift of d; with the signed cos(theta) added,
     more than 80% of it goes.  Probability 0.4.

FIRST RUN (04:23; kept as *_charge_column_as_read.*): D1 half right (the Q rows carry +19 and +20 statistical
errors of the +8 and +36; the mean-mass rows -11 and +16), D2 wrong, D3 "right" for the wrong reason, D4 wrong.
What it found instead: the forward-backward asymmetry of the two samples is equal and OPPOSITE (+0.0163 against
-0.0156), in every |y| bin.  Cause: columns 6 and 10 of the ZTG1 files (and of the J/psi gun files) hold the
sign of the PDG code, written by `id() > 0 ? 1 : -1`; the code 13 is the NEGATIVE muon, so the column is minus
the charge.  kernel_pass_z.py read it as the charge.  The events themselves are right; only the label of the
column is wrong.  From here on the charge is minus the column (CHARGE_FROM_COLUMN).

Written before the second run (2026-11-28, 04:24):
 R1  the forward-backward asymmetry of the new sample has the sign of the old pool, and overall lies within
     0.004 of it.  Probability 0.8.
 R2  the shift of d is below 3 statistical errors in both groups.  Probability 0.6 (the two generators can
     still differ in the weak mixing angle and the parton densities).
 R3  the mean-mass difference becomes the same in the four classes, each between -60 and -35 MeV.
     Probability 0.8.
 R4  the shift of a of the barrel stays between -24 and -15 statistical errors.  Probability 0.7.

usage: python -B d_shift_anatomy.py     (GPU; about a minute)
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
sys.path.insert(0, os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"))
import g3fit3 as G3  # noqa: E402
import g3fit3_gpu as GG  # noqa: E402
from otus_fastsim.anchors import cells as grid  # noqa: E402

PARS = ("a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0", "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1")
PARTS = os.path.join(ROOT, "studies", "G3-r", "parts")
CELLS = (4, 8, 9, 13, 14, 19)
CLS = ("barrel+ barrel-", "barrel+ endcap-", "endcap+ barrel-", "endcap+ endcap-")
STAT = ("mean mass", "variance", "Q")
MMU = 0.1056583745
CHARGE_FROM_COLUMN = -1      # the files hold the sign of the PDG code; 13 is the negative muon
Y_EDGES = np.array([0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4])
C_EDGES = np.linspace(-1.0, 1.0, 11)


def to_np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def sums_of(pool, seed, n_rep, weights=None):
    P = GG.pool_to_device(pool)
    m = GG.make_model("Z", P, np.arange(pool["n"]), seed, n_rep=n_rep, weights=weights)
    s = to_np(GG.model_sums(m, None))
    GG.free(m)
    return s


def gen(pool):
    """Generator-level quantities of a pool (arrays of 2n: first muons, then second muons)."""
    n = pool["n"]
    pt, eta, phi, q = pool["gpt"].astype(np.float64), pool["eta"].astype(np.float64), pool["phi"].astype(np.float64), pool["q"]
    pos1 = q[:n] > 0
    pick = lambda x, plus: np.where(pos1 == plus, x[:n], x[n:])
    ptp, etap, phip, ptm, etam, phim = pick(pt, True), pick(eta, True), pick(phi, True), pick(pt, False), pick(eta, False), pick(phi, False)

    def p4(p, e, f):
        return np.sqrt(p * p * np.cosh(e) ** 2 + MMU * MMU), p * np.cos(f), p * np.sin(f), p * np.sinh(e)
    ep, xp, yp, zp = p4(ptp, etap, phip)
    em, xm, ym, zm = p4(ptm, etam, phim)
    e, px, py, pz = ep + em, xp + xm, yp + ym, zp + zm
    m2 = np.clip(e * e - px * px - py * py - pz * pz, 1e-12, None)
    mass, qt2 = np.sqrt(m2), px * px + py * py
    # Collins-Soper cos(theta) of the negative muon, the quark along the pair's pz
    ccs = ((em + zm) * (ep - zp) - (em - zm) * (ep + zp)) / np.sqrt(m2 * (m2 + qt2)) * np.sign(pz)
    cell = np.asarray(grid.assign(pt[:n], eta[:n], pt[n:], eta[n:])["cell"])
    gp, gm = (np.abs(etap) >= 1.2).astype(int), (np.abs(etam) >= 1.2).astype(int)
    return {"mass": mass, "ptll": np.sqrt(qt2), "absy": np.abs(0.5 * np.log((e + pz) / (e - pz))), "ccs": ccs, "Q": 1.0 / ptp - 1.0 / ptm,
            "cls": 2 * gp + gm, "sel": np.isin(cell, CELLS) & (mass >= 81.0) & (mass < 101.0)}


def wmean(x, w):
    sw = w.sum()
    mu = float((w * x).sum() / sw)
    return mu, float(np.sqrt((w * w * (x - mu) ** 2).sum()) / sw)


def gen_readings(g, w=None):
    w = np.ones(g["mass"].size) if w is None else w
    s = g["sel"]
    out = {"pairs": int(s.sum()), "Q_by_class_1e4_per_GeV": {}, "share_by_class": {}, "afb": {}}
    for c, name in enumerate(CLS):
        k = s & (g["cls"] == c)
        mu, er = wmean(g["Q"][k], w[k])
        out["Q_by_class_1e4_per_GeV"][name] = [1e4 * mu, 1e4 * er]
        out["share_by_class"][name] = float(w[k].sum() / w[s].sum())
    fb = np.sign(g["ccs"])
    regions = {"all": s}
    for lo, hi in ((0.0, 0.8), (0.8, 1.6), (1.6, 2.4)):
        regions["|y| %.1f to %.1f" % (lo, hi)] = s & (g["absy"] >= lo) & (g["absy"] < hi)
    for lo, hi in ((81.0, 89.0), (89.0, 93.0), (93.0, 101.0)):
        regions["mass %d to %d" % (lo, hi)] = s & (g["mass"] >= lo) & (g["mass"] < hi)
    for name, k in regions.items():
        out["afb"][name] = list(wmean(fb[k], w[k]))
    out["mean_pair_pt"], out["mean_abs_y"] = wmean(g["ptll"][s], w[s])[0], wmean(g["absy"][s], w[s])[0]
    return out


def ratio_weights(ref, new, w_new, keys, edges):
    """Per row of `new`: (share of ref) / (weighted share of new) in the 2D bins of the two keys, from the
    selected pairs; rows outside the edges take the nearest bin; empty bins give 1."""
    def idx(g):
        i = np.clip(np.searchsorted(edges[0], g[keys[0]], side="right") - 1, 0, len(edges[0]) - 2)
        j = np.clip(np.searchsorted(edges[1], g[keys[1]], side="right") - 1, 0, len(edges[1]) - 2)
        return i * (len(edges[1]) - 1) + j
    nb = (len(edges[0]) - 1) * (len(edges[1]) - 1)
    ir, inw = idx(ref), idx(new)
    hr = np.bincount(ir[ref["sel"]], minlength=nb).astype(np.float64)
    hn = np.bincount(inw[new["sel"]], weights=w_new[new["sel"]], minlength=nb)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where((hr > 0) & (hn > 0), (hr / hr.sum()) / (hn / hn.sum()), 1.0)
    return r[inw]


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
    new = {"n": int(a.shape[0]), "q": (CHARGE_FROM_COLUMN * cat(6, 10)).astype(np.int8), "pt": cat(3, 7).astype(np.float32), "gpt": cat(3, 7).astype(np.float64),
           "eta": cat(4, 8).astype(np.float32), "phi": cat(5, 9).astype(np.float32)}
    del a

    # ---- part 2 first (it also gives the weights of part 3)
    go, gn = gen(old), gen(new)
    pt_edges = np.concatenate([[0.0], np.quantile(go["ptll"][go["sel"]], np.linspace(0, 1, 13)[1:-1]), [1e9]])
    w1 = ratio_weights(go, gn, np.ones(new["n"]), ("ptll", "absy"), (pt_edges, Y_EDGES))
    w2 = w1 * ratio_weights(go, gn, w1, ("absy", "ccs"), (Y_EDGES, C_EDGES))
    res = {"generator_level": {"old_pool": gen_readings(go), "new": gen_readings(gn), "new_weighted_pt_y": gen_readings(gn, w1),
                               "new_weighted_pt_y_costheta": gen_readings(gn, w2)},
           "weights": {"pt_y": [float(w1.min()), float(w1.max())], "pt_y_costheta": [float(w2.min()), float(w2.max())],
                       "effective_share_pt_y": float(w1.sum() ** 2 / (w1 * w1).sum() / w1.size),
                       "effective_share_pt_y_costheta": float(w2.sum() ** 2 / (w2 * w2).sum() / w2.size)}}
    print("=== generator level (six cells, 81 to 101 GeV) ===")
    for k, v in res["generator_level"].items():
        print("%-28s pairs %9d  <pT(ll)> %.2f  <|y|> %.3f" % (k, v["pairs"], v["mean_pair_pt"], v["mean_abs_y"]))
        print("   share by class: " + "  ".join("%.3f" % v["share_by_class"][c] for c in CLS))
        print("   Q by class (1e-4/GeV): " + "  ".join("%+.3f±%.3f" % tuple(v["Q_by_class_1e4_per_GeV"][c]) for c in CLS))
        print("   A_FB: " + "  ".join("%s %+.4f±%.4f" % (n, x[0], x[1]) for n, x in v["afb"].items()))
    print("weights:", json.dumps(res["weights"]))

    # ---- parts 1 and 3: through the kernel
    sets = {"old": sums_of(old, [74140001], 16), "old_2": sums_of(old, [74140002], 16), "new": sums_of(new, [74140011], 2),
            "new_w_pt_y": sums_of(new, [74140011], 2, weights=w1), "new_w_pt_y_costheta": sums_of(new, [74140011], 2, weights=w2)}
    st = {k: G3.stats3("Z", v)[0] for k, v in sets.items()}
    bins = np.nonzero(used)[0]
    cls_of_row = np.repeat(bins % 4, 3)
    stat_of_row = np.tile(np.arange(3), bins.size)

    def diff(x, y):
        d = np.zeros(cfg["J"].shape[0])
        d[:nz] = (st[x] - st[y])[used].reshape(-1)
        return d

    d0 = diff("new", "old")
    th = -proj @ d0
    res["shift"] = {p: float(th[i]) for i, p in enumerate(PARS)}
    res["split"] = {}
    print("\n=== part 1: the shift split by statistic and by class (in statistical errors) ===")
    print("%-9s %8s | %8s %8s %8s | " % ("par", "total", *STAT) + " ".join("%16s" % c for c in CLS))
    for i, p in enumerate(PARS):
        by_stat = [float(-(proj[i, :nz] * d0[:nz])[stat_of_row == k].sum() / err_stat[i]) for k in range(3)]
        by_cls = [float(-(proj[i, :nz] * d0[:nz])[cls_of_row == c].sum() / err_stat[i]) for c in range(4)]
        q_by_cls = [float(-(proj[i, :nz] * d0[:nz])[(cls_of_row == c) & (stat_of_row == 2)].sum() / err_stat[i]) for c in range(4)]
        res["split"][p] = {"total": float(th[i] / err_stat[i]), "by_statistic": dict(zip(STAT, by_stat)), "by_class": dict(zip(CLS, by_cls)),
                           "Q_rows_by_class": dict(zip(CLS, q_by_cls))}
        print("%-9s %+8.1f | %+8.1f %+8.1f %+8.1f | " % (p, th[i] / err_stat[i], *by_stat) + " ".join("%+16.1f" % v for v in by_cls))
    w_exp = cfg["expect_Z"][used]
    print("statistics, new minus old, by class (weighted by expected pairs): ")
    res["statistics_by_class"] = {}
    for c, name in enumerate(CLS):
        k = (bins % 4) == c
        dd = d0[:nz].reshape(-1, 3)[k]
        v = [float((w_exp[k] * dd[:, i]).sum() / w_exp[k].sum()) for i in range(3)]
        res["statistics_by_class"][name] = {"bins": int(k.sum()), "mean_mass_MeV": 1000 * v[0], "variance_GeV2": v[1], "Q_1e4_per_GeV": 1e4 * v[2]}
        print("   %-18s bins %3d  mean %+7.1f MeV  variance %+.4f GeV^2  Q %+.3f e-4/GeV" % (name, int(k.sum()), 1000 * v[0], v[1], 1e4 * v[2]))

    print("\n=== part 3: what is left after weighting the new sample to the old pool (shift in statistical errors) ===")
    print("%-9s %10s %10s %14s %10s" % ("par", "none", "pT, |y|", "+ cos(theta)", "null old"))
    res["after_weighting"] = {}
    alt = {k: -proj @ diff(k, "old") for k in ("new_w_pt_y", "new_w_pt_y_costheta", "old_2")}
    for i, p in enumerate(PARS):
        row = [th[i] / err_stat[i]] + [alt[k][i] / err_stat[i] for k in ("new_w_pt_y", "new_w_pt_y_costheta", "old_2")]
        res["after_weighting"][p] = dict(zip(("none", "pt_y", "pt_y_costheta", "null_old_two_seeds"), [float(v) for v in row]))
        print("%-9s %+10.1f %+10.1f %+14.1f %+10.1f" % (p, *row))
    np.savez(os.path.join(HERE, "d_shift_anatomy_stats.npz"), used=used, **{"st_" + k: v for k, v in st.items()})
    with open(os.path.join(HERE, "d_shift_anatomy.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
