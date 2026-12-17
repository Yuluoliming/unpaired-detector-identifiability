# -*- coding: utf-8 -*-
"""Data-side sums of the charge rows (probe; CPU only; numpy; no torch).

Label: probe; my check, no second implementation.  Numbers not to be quoted.
Design: DESIGN.md of this folder (2026-12-09).  The pre-registration keeps the data's charge reading unread, so this
script forms NO charge-signed quantity of the data.  What it forms, per row (group g = 8 x 8 coarse eta bins of the
mu+ and the mu-, class hi / lo of the softer muon's pT):
    S1 = sum s_m c          (the data's count of the row, soft window and soft class membership)
    S2 = sum (s_m c)^2      (so that N_eff = S1^2 / S2)
    Q2 = sum s_m c q^2      (so that E[q^2] = Q2 / S1)
with q^2 = (1/pT1 - 1/pT2)^2, which does not change when the two charges are swapped.  The sign of the charge of
muon 1 is used only to say which muon is the "mu+" for the group index (as nd_data / gt_data_z do), never to sign q.
There is no line in this file that multiplies anything by a charge or by the signed difference.

Selection: exactly gt_data_z.py's '_glob' variant, opposite-sign pairs: both muons with a stored impact parameter
(gt_common.has_ip), mass in the read range [77, 105).  s_m = the frozen soft window (81, 101, tau 0.25 GeV).
c_hi = sigmoid((min(pT1, pT2) - 30) / tau_P), c_lo = 1 - c_hi, tau_P in (0.25, 0.5, 1.0).
Known answer KD (written before the run): sum over groups and the two classes of S1 equals gt_data_z.json's
    sum_s_per_window['_glob']['opposite_sign'][0] to 1e-9 relative, for each tau_P (c_hi + c_lo = 1).
usage: python -B qc_data.py [--smoke]  -> qc_data_z[_smoke].npz, qc_data_z[_smoke].json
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
SMOKE = "--smoke" in sys.argv
M0, LO, HI, TAU = 91.1876, 81.0, 101.0, 0.25
READ = (77.0, 105.0)
PCUT = 30.0
TAUS = (0.25, 0.5, 1.0)


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -700.0, 700.0)))


def ie(e):
    return np.clip(np.floor((e + 2.4) / 0.6).astype(np.int64), 0, 7)


def main():
    t0 = time.time()
    S1 = np.zeros((len(TAUS), 64, 2))
    S2 = np.zeros((len(TAUS), 64, 2))
    Q2 = np.zeros((len(TAUS), 64, 2))
    n_pairs = 0
    files = [os.path.join(SRC, "pairs_dmB_smoke.npz")] if SMOKE else sorted(glob.glob(os.path.join(SRC, "pairs_dm?.npz")))
    files = [f for f in files if "smoke" in f or not SMOKE]
    for p in files:
        with np.load(p) as d:
            g = lambda k: np.asarray(d[k]).astype(np.float64)
            m, pt1, pt2, e1, e2 = g("m"), g("pt1"), g("pt2"), g("eta1"), g("eta2")
            r1, r2, s1, s2 = g("dxy1"), g("dxy2"), g("dxyErr1"), g("dxyErr2")
            opp = np.asarray(d["os"]).astype(bool)
            pos1 = np.asarray(d["q1"]) > 0                       # which muon is the mu+: only for the group index
        k = (m >= READ[0]) & (m < READ[1]) & opp & G.has_ip(r1, r2, s1, s2)
        m, pt1, pt2, e1, e2, pos1 = m[k], pt1[k], pt2[k], e1[k], e2[k], pos1[k]
        n_pairs += int(k.sum())
        ep, en = np.where(pos1, e1, e2), np.where(pos1, e2, e1)
        grp = ie(ep) * 8 + ie(en)
        sm = sig((m - LO) / TAU) * sig((HI - m) / TAU)
        ps = np.minimum(pt1, pt2)
        q2 = (1.0 / pt1 - 1.0 / pt2) ** 2                          # the square only
        for it, tp in enumerate(TAUS):
            chi = sig((ps - PCUT) / tp)
            for cls, c in ((0, chi), (1, 1.0 - chi)):              # 0: hi, 1: lo
                w = sm * c
                S1[it, :, cls] += np.bincount(grp, weights=w, minlength=64)
                S2[it, :, cls] += np.bincount(grp, weights=w * w, minlength=64)
                Q2[it, :, cls] += np.bincount(grp, weights=w * q2, minlength=64)
        print("  %s: %d pairs so far (%.0f s)" % (os.path.basename(p), n_pairs, time.time() - t0), flush=True)
    tag = "_smoke" if SMOKE else ""
    np.savez(os.path.join(HERE, "qc_data_z%s.npz" % tag), S1=S1, S2=S2, Q2=Q2, taus=np.array(TAUS), pcut=PCUT)
    rep = {"label": "probe; data-side sums of the charge rows; no charge-signed quantity", "smoke": SMOKE, "pairs": n_pairs, "taus": list(TAUS),
           "sum_S1_per_tau": [float(S1[i].sum()) for i in range(len(TAUS))]}
    ref = os.path.join(PROBES, "2026-12-09_global_track_rule", "gt_data_z.json")
    if not SMOKE and os.path.exists(ref):
        r = json.load(open(ref, encoding="utf-8"))["sum_s_per_window"]["_glob"]["opposite_sign"][0]
        rel = [abs(float(S1[i].sum()) - r) / r for i in range(len(TAUS))]
        rep["KD"] = {"reference_sum_s": r, "relative_differences": rel, "pass": bool(max(rel) < 1e-9)}
        print("KD: sum of S1 against gt_data_z.json %.1f: relative differences %s -> %s" % (r, " ".join("%.1e" % v for v in rel), rep["KD"]["pass"]))
    used = (S1[1] >= 400)
    rep["rows_with_S1_at_least_400_tau0.5"] = int(used.sum())
    rep["hi_rows"], rep["lo_rows"] = int(used[:, 0].sum()), int(used[:, 1].sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        rep["Eq2_range_over_used_rows_tau0.5"] = [float(np.nanmin((Q2[1] / S1[1])[used])), float(np.nanmax((Q2[1] / S1[1])[used]))]
    rep["wall_s"] = time.time() - t0
    json.dump(rep, open(os.path.join(HERE, "qc_data_z%s.json" % tag), "w", encoding="utf-8"), indent=1)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
