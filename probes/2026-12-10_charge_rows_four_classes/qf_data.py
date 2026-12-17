# -*- coding: utf-8 -*-
"""Data-side sums of the charge rows in four classes (probe; CPU only; numpy; no torch).

Label: probe; my check, no second implementation.  Numbers not to be quoted.  Design: DESIGN.md of this folder.
This script forms NO charge-signed quantity of the data.  Per row (group = 8 x 8 coarse eta bins of the mu+ and the
mu-; class = softer muon above / below P  x  pair pT below / above T) it forms
    S1 = sum s_m c,   S2 = sum (s_m c)^2,   Q2 = sum s_m c q^2,      q^2 = (1/pT1 - 1/pT2)^2
which do not change when the two charges are exchanged.  The charge of muon 1 is used only to say which muon is the
"mu+" for the group index (as qc_data.py).  The pair pT is |pT1 + pT2| (vectors) from the stored pT and phi.

Selection: exactly qc_data.py's (opposite-sign pairs of gt_data_z.py's '_glob' variant, mass in [77, 105)).
Class index: 0 = soft hi, pair lo; 1 = soft hi, pair hi; 2 = soft lo, pair lo; 3 = soft lo, pair hi.
Configurations (name: P, tau_P, T, tau_T), all in one pass:
    main 30 0.5 12 1.0 | tauT0.5 30 0.5 12 0.5 | tauT2 30 0.5 12 2.0 | T10 30 0.5 10 1.0 | T14 30 0.5 14 1.0 | P25 25 0.5 12 1.0
Also reported (counts only): the share of each class, and the weighted quantiles of the pair pT in the soft window.
Known answers (DESIGN.md): KDa (merged over the pair-pT classes = the stored two-class sums), KDb (sum of S1).
usage: python -B qf_data.py [--smoke]  -> qf_data_z[_smoke].npz, qf_data_z[_smoke].json
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROBES, "2026-12-09_global_track_rule"))
import gt_common as G  # noqa: E402

SRC = "D:/otus_program_data/probe_cache/z_wing_2026-12-09"
QC = os.path.join(PROBES, "2026-12-09_charge_rows_in_the_chain")
SMOKE = "--smoke" in sys.argv
LO, HI, TAU = 81.0, 101.0, 0.25
READ = (77.0, 105.0)
CONFIGS = [("main", 30.0, 0.5, 12.0, 1.0), ("tauT0.5", 30.0, 0.5, 12.0, 0.5), ("tauT2", 30.0, 0.5, 12.0, 2.0),
           ("T10", 30.0, 0.5, 10.0, 1.0), ("T14", 30.0, 0.5, 14.0, 1.0), ("P25", 25.0, 0.5, 12.0, 1.0)]


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -700.0, 700.0)))


def ie(e):
    return np.clip(np.floor((e + 2.4) / 0.6).astype(np.int64), 0, 7)


def wquantile(v, w, qs):
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return [float(v[o][np.searchsorted(c, q * c[-1])]) for q in qs]


def main():
    t0 = time.time()
    nc = len(CONFIGS)
    S1, S2, Q2 = np.zeros((nc, 64, 4)), np.zeros((nc, 64, 4)), np.zeros((nc, 64, 4))
    n_pairs = 0
    keep_pt, keep_w = [], []
    files = [os.path.join(SRC, "pairs_dmB_smoke.npz")] if SMOKE else sorted(glob.glob(os.path.join(SRC, "pairs_dm?.npz")))
    for p in files:
        with np.load(p) as d:
            g = lambda k: np.asarray(d[k]).astype(np.float64)
            m, pt1, pt2, e1, e2, f1, f2 = g("m"), g("pt1"), g("pt2"), g("eta1"), g("eta2"), g("phi1"), g("phi2")
            r1, r2, s1, s2 = g("dxy1"), g("dxy2"), g("dxyErr1"), g("dxyErr2")
            opp = np.asarray(d["os"]).astype(bool)
            pos1 = np.asarray(d["q1"]) > 0                       # which muon is the mu+: only for the group index
        k = (m >= READ[0]) & (m < READ[1]) & opp & G.has_ip(r1, r2, s1, s2)
        m, pt1, pt2, e1, e2, f1, f2, pos1 = m[k], pt1[k], pt2[k], e1[k], e2[k], f1[k], f2[k], pos1[k]
        n_pairs += int(k.sum())
        ep, en = np.where(pos1, e1, e2), np.where(pos1, e2, e1)
        grp = ie(ep) * 8 + ie(en)
        sm = sig((m - LO) / TAU) * sig((HI - m) / TAU)
        ps = np.minimum(pt1, pt2)
        ptll = np.sqrt(np.maximum(pt1 * pt1 + pt2 * pt2 + 2.0 * pt1 * pt2 * np.cos(f1 - f2), 0.0))
        q2 = (1.0 / pt1 - 1.0 / pt2) ** 2                          # the square only
        keep_pt.append(ptll)
        keep_w.append(sm)
        for ic, (_, P, tP, T, tT) in enumerate(CONFIGS):
            a_hi, b_hi = sig((ps - P) / tP), sig((ptll - T) / tT)
            for cls, c in enumerate((a_hi * (1.0 - b_hi), a_hi * b_hi, (1.0 - a_hi) * (1.0 - b_hi), (1.0 - a_hi) * b_hi)):
                w = sm * c
                S1[ic, :, cls] += np.bincount(grp, weights=w, minlength=64)
                S2[ic, :, cls] += np.bincount(grp, weights=w * w, minlength=64)
                Q2[ic, :, cls] += np.bincount(grp, weights=w * q2, minlength=64)
        print("  %s: %d pairs so far (%.0f s)" % (os.path.basename(p), n_pairs, time.time() - t0), flush=True)
    tag = "_smoke" if SMOKE else ""
    np.savez(os.path.join(HERE, "qf_data_z%s.npz" % tag), S1=S1, S2=S2, Q2=Q2, names=np.array([c[0] for c in CONFIGS]),
             P=np.array([c[1] for c in CONFIGS]), tauP=np.array([c[2] for c in CONFIGS]), T=np.array([c[3] for c in CONFIGS]), tauT=np.array([c[4] for c in CONFIGS]))
    ptll, wgt = np.concatenate(keep_pt), np.concatenate(keep_w)
    rep = {"label": "probe; data-side sums of the charge rows in four classes; no charge-signed quantity", "smoke": SMOKE, "pairs": n_pairs,
           "configurations": [{"name": c[0], "P": c[1], "tau_P": c[2], "T": c[3], "tau_T": c[4]} for c in CONFIGS],
           "class_order": ["soft hi, pair lo", "soft hi, pair hi", "soft lo, pair lo", "soft lo, pair hi"],
           "sum_S1": {c[0]: float(S1[i].sum()) for i, c in enumerate(CONFIGS)},
           "share_of_S1_per_class": {c[0]: [float(v) for v in S1[i].sum(axis=0) / S1[i].sum()] for i, c in enumerate(CONFIGS)},
           "rows_with_S1_at_least_400": {c[0]: [int(v) for v in (S1[i] >= 400).sum(axis=0)] for i, c in enumerate(CONFIGS)},
           "pair_pT_quantiles_in_the_soft_window_GeV": dict(zip(["0.25", "0.5", "0.75"], wquantile(ptll, wgt, [0.25, 0.5, 0.75]))),
           "share_of_the_window_below_12_GeV_hard_edge": float(wgt[ptll < 12.0].sum() / wgt.sum())}
    T_ = rep["tests"] = {}
    old = os.path.join(QC, "qc_data_z%s.npz" % tag)
    if os.path.exists(old):
        z = np.load(old)
        it = int(np.argmin(np.abs(z["taus"] - 0.5)))
        worst = {}
        for key, new in (("S1", S1[0]), ("Q2", Q2[0])):
            ref = np.asarray(z[key][it], dtype=np.float64)                       # (64, 2): hi, lo
            mer = np.stack([new[:, 0] + new[:, 1], new[:, 2] + new[:, 3]], axis=1)
            ok = np.asarray(z["S1"][it]) >= 1.0
            worst[key] = float(np.max(np.abs(mer[ok] - ref[ok]) / np.abs(ref[ok])))
        T_["KDa"] = {"largest_relative_difference": worst, "pass": bool(max(worst.values()) < 1e-9)}
        print("KDa: merged over the pair-pT classes against qc_data_z.npz: %s -> %s" % (worst, T_["KDa"]["pass"]))
    ref = os.path.join(PROBES, "2026-12-09_global_track_rule", "gt_data_z.json")
    if not SMOKE and os.path.exists(ref):
        r = json.load(open(ref, encoding="utf-8"))["sum_s_per_window"]["_glob"]["opposite_sign"][0]
        rel = {c[0]: abs(float(S1[i].sum()) - r) / r for i, c in enumerate(CONFIGS)}
        T_["KDb"] = {"reference_sum_s": r, "relative_differences": rel, "pass": bool(max(rel.values()) < 1e-9)}
        print("KDb: sum of S1 against gt_data_z.json %.1f: largest relative difference %.1e -> %s" % (r, max(rel.values()), T_["KDb"]["pass"]))
    rep["wall_s"] = time.time() - t0
    json.dump(rep, open(os.path.join(HERE, "qf_data_z%s.json" % tag), "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: rep[k] for k in ("pairs", "share_of_S1_per_class", "rows_with_S1_at_least_400", "pair_pT_quantiles_in_the_soft_window_GeV",
                                          "share_of_the_window_below_12_GeV_hard_edge")}, indent=1))


if __name__ == "__main__":
    main()
