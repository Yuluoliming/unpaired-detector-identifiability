# -*- coding: utf-8 -*-
"""First unblinding of the Z data-side charge-signed sums in four classes (FGDATA1 step 1; CPU only).

Frozen specification: task_book/PREREG_v1_SECTIONS_7_TO_9_FROZEN_2026-12-11.md
Design & predictions:  task_book/OTUS_PROJECT_FGDATA1_DESIGN_NOTES_2026-12-11.md

Selection & binning: identical to probes/2026-12-10_charge_rows_four_classes/qf_data.py
  (opposite-sign global-track pairs in [77, 105) GeV with impact-parameter cuts, soft window [81, 101] tau=0.25 GeV,
   8 x 8 (eta+, eta-) groups x 4 soft-muon/pair-pT classes across 6 configs).

Known answers:
  KFD1: S1, S2, Q2 match stored qf_data_z[_smoke].npz within 1e-13 relative across all 6 configs.
  KFD2: Cauchy-Schwarz Q1^2 <= S1 * Q2 holds on every (cfg, group, class), and swapping charge signs in
        memory negates Q1 while leaving S1, S2, Q2 invariant to 1e-14.

usage: python -B fgdata1_qdata.py [--smoke]  -> fgdata1_qdata_z[_smoke].npz, S1_qdata[_smoke].json
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PROBES = os.path.join(ROOT, "probes")
QF_DIR = os.path.join(PROBES, "2026-12-10_charge_rows_four_classes")
sys.path.insert(0, os.path.join(PROBES, "2026-12-09_global_track_rule"))
import gt_common as G  # noqa: E402

SRC = "D:/otus_program_data/probe_cache/z_wing_2026-12-09"
SMOKE = "--smoke" in sys.argv
TAG = "_smoke" if SMOKE else ""
LO, HI, TAU = 81.0, 101.0, 0.25
READ = (77.0, 105.0)
CONFIGS = [
    ("main", 30.0, 0.5, 12.0, 1.0),
    ("tauT0.5", 30.0, 0.5, 12.0, 0.5),
    ("tauT2", 30.0, 0.5, 12.0, 2.0),
    ("T10", 30.0, 0.5, 10.0, 1.0),
    ("T14", 30.0, 0.5, 14.0, 1.0),
    ("P25", 25.0, 0.5, 12.0, 1.0),
]


def sig(z):
    """Numerically safe logistic sigmoid matching qf_data.py."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -700.0, 700.0)))


def ie(e):
    """Coarse 0.6-wide eta bin index in 0..7 matching qf_data.py."""
    return np.clip(np.floor((e + 2.4) / 0.6).astype(np.int64), 0, 7)


def main():
    t0 = time.time()
    nc = len(CONFIGS)
    S1 = np.zeros((nc, 64, 4), dtype=np.float64)
    S2 = np.zeros((nc, 64, 4), dtype=np.float64)
    Q1 = np.zeros((nc, 64, 4), dtype=np.float64)
    Q2 = np.zeros((nc, 64, 4), dtype=np.float64)
    # In-memory charge-swap check accumulators for KFD2
    S1_sw = np.zeros((nc, 64, 4), dtype=np.float64)
    S2_sw = np.zeros((nc, 64, 4), dtype=np.float64)
    Q1_sw = np.zeros((nc, 64, 4), dtype=np.float64)
    Q2_sw = np.zeros((nc, 64, 4), dtype=np.float64)

    files = [os.path.join(SRC, "pairs_dmB_smoke.npz")] if SMOKE else sorted(glob.glob(os.path.join(SRC, "pairs_dm?.npz")))
    assert len(files) > 0, f"No Z pair caches found in {SRC}"
    n_pairs = 0

    for p in files:
        with np.load(p) as d:
            g = lambda k: np.asarray(d[k]).astype(np.float64)
            m, pt1, pt2, e1, e2, f1, f2 = g("m"), g("pt1"), g("pt2"), g("eta1"), g("eta2"), g("phi1"), g("phi2")
            r1, r2, s1, s2 = g("dxy1"), g("dxy2"), g("dxyErr1"), g("dxyErr2")
            opp = np.asarray(d["os"]).astype(bool)
            pos1 = np.asarray(d["q1"]) > 0
        k = (m >= READ[0]) & (m < READ[1]) & opp & G.has_ip(r1, r2, s1, s2)
        m, pt1, pt2, e1, e2, f1, f2, pos1 = m[k], pt1[k], pt2[k], e1[k], e2[k], f1[k], f2[k], pos1[k]
        n_pairs += int(k.sum())

        ep, en = np.where(pos1, e1, e2), np.where(pos1, e2, e1)
        grp = ie(ep) * 8 + ie(en)
        # Charge-swapped group swaps (eta+, eta-)
        grp_sw = ie(en) * 8 + ie(ep)

        sm = sig((m - LO) / TAU) * sig((HI - m) / TAU)
        ps = np.minimum(pt1, pt2)
        ptll = np.sqrt(np.maximum(pt1 * pt1 + pt2 * pt2 + 2.0 * pt1 * pt2 * np.cos(f1 - f2), 0.0))

        pt_pos = np.where(pos1, pt1, pt2)
        pt_neg = np.where(pos1, pt2, pt1)
        q = 1.0 / pt_pos - 1.0 / pt_neg
        q2 = (1.0 / pt1 - 1.0 / pt2) ** 2

        for ic, (_, P, tP, T, tT) in enumerate(CONFIGS):
            a_hi, b_hi = sig((ps - P) / tP), sig((ptll - T) / tT)
            classes = (a_hi * (1.0 - b_hi), a_hi * b_hi, (1.0 - a_hi) * (1.0 - b_hi), (1.0 - a_hi) * b_hi)
            for cls, c in enumerate(classes):
                w = sm * c
                ww = w * w
                wq = w * q
                wq2 = w * q2
                S1[ic, :, cls] += np.bincount(grp, weights=w, minlength=64)
                S2[ic, :, cls] += np.bincount(grp, weights=ww, minlength=64)
                Q1[ic, :, cls] += np.bincount(grp, weights=wq, minlength=64)
                Q2[ic, :, cls] += np.bincount(grp, weights=wq2, minlength=64)

                # Charge-swapped accumulation: pos/neg swap negates q, maps bin (i, j) -> (j, i)
                S1_sw[ic, :, cls] += np.bincount(grp_sw, weights=w, minlength=64)
                S2_sw[ic, :, cls] += np.bincount(grp_sw, weights=ww, minlength=64)
                Q1_sw[ic, :, cls] += np.bincount(grp_sw, weights=-wq, minlength=64)
                Q2_sw[ic, :, cls] += np.bincount(grp_sw, weights=wq2, minlength=64)

        print("  %s: %d pairs so far (%.1f s)" % (os.path.basename(p), n_pairs, time.time() - t0), flush=True)

    # Known Answer KFD1: match blind qf_data_z[_smoke].npz within 1e-13 relative
    ref_npz = np.load(os.path.join(QF_DIR, "qf_data_z%s.npz" % TAG))
    kfd1_worst = {}
    for key, arr in (("S1", S1), ("S2", S2), ("Q2", Q2)):
        ref = np.asarray(ref_npz[key], dtype=np.float64)
        mask = np.abs(ref) > 0
        rel_diff = float(np.max(np.abs(arr[mask] - ref[mask]) / np.abs(ref[mask])))
        kfd1_worst[key] = rel_diff
    kfd1_pass = bool(max(kfd1_worst.values()) < 1e-13)

    # Known Answer KFD2: Cauchy-Schwarz Q1^2 <= S1*Q2 and charge-swap negation under bin transpose
    cs_excess = float(np.max(Q1 * Q1 - S1 * Q2))
    cs_ok = bool(np.all(Q1 * Q1 <= S1 * Q2 + 1e-12 * np.maximum(S1 * Q2, 1.0)))

    def transpose_bins(x):
        return x.reshape(nc, 8, 8, 4).transpose(0, 2, 1, 3).reshape(nc, 64, 4)

    swap_errs = {
        "S1": float(np.max(np.abs(transpose_bins(S1_sw) - S1) / np.maximum(np.abs(S1), 1.0))),
        "S2": float(np.max(np.abs(transpose_bins(S2_sw) - S2) / np.maximum(np.abs(S2), 1.0))),
        "Q2": float(np.max(np.abs(transpose_bins(Q2_sw) - Q2) / np.maximum(np.abs(Q2), 1e-12))),
        "Q1_neg": float(np.max(np.abs(transpose_bins(Q1_sw) + Q1) / np.maximum(np.abs(Q1), 1e-12))),
    }
    swap_ok = bool(max(swap_errs.values()) < 1e-14)
    kfd2_pass = bool(cs_ok and swap_ok)

    # Diagnostic on S1 >= 400 main rows: max((Q1/S1)^2 / (Q2/S1))
    m_ok = S1[0] >= 400.0
    r_main = Q1[0][m_ok] / S1[0][m_ok]
    q2_main = Q2[0][m_ok] / S1[0][m_ok]
    max_r2_over_q2 = float(np.max((r_main ** 2) / q2_main)) if m_ok.any() else 0.0
    max_abs_R_main = float(np.max(np.abs(r_main))) if m_ok.any() else 0.0
    mean_R_main = float(np.average(r_main, weights=S1[0][m_ok])) if m_ok.any() else 0.0

    npz_path = os.path.join(HERE, "fgdata1_qdata_z%s.npz" % TAG)
    np.savez(
        npz_path,
        S1=S1,
        S2=S2,
        Q1=Q1,
        Q2=Q2,
        names=np.array([c[0] for c in CONFIGS]),
        P=np.array([c[1] for c in CONFIGS]),
        tauP=np.array([c[2] for c in CONFIGS]),
        T=np.array([c[3] for c in CONFIGS]),
        tauT=np.array([c[4] for c in CONFIGS]),
    )

    rep = {
        "label": "formal data stage FGDATA1 step 1: unblinded 4-class Z charge sums",
        "smoke": SMOKE,
        "pairs": n_pairs,
        "configurations": [{"name": c[0], "P": c[1], "tau_P": c[2], "T": c[3], "tau_T": c[4]} for c in CONFIGS],
        "class_order": ["soft hi, pair lo", "soft hi, pair hi", "soft lo, pair lo", "soft lo, pair hi"],
        "sum_S1": {c[0]: float(S1[i].sum()) for i, c in enumerate(CONFIGS)},
        "rows_with_S1_at_least_400": {c[0]: [int(v) for v in (S1[i] >= 400).sum(axis=0)] for i, c in enumerate(CONFIGS)},
        "main_S1_ge_400_summary": {
            "n_rows_S1_ge_400": int(m_ok.sum()),
            "weighted_mean_R": mean_R_main,
            "max_abs_R": max_abs_R_main,
            "max_R2_over_Q2": max_r2_over_q2,
        },
        "tests": {
            "KFD1": {"largest_relative_difference": kfd1_worst, "pass": kfd1_pass},
            "KFD2": {"cauchy_schwarz_max_excess": cs_excess, "cauchy_schwarz_ok": cs_ok, "swap_errors": swap_errs, "pass": kfd2_pass},
        },
        "wall_s": time.time() - t0,
    }
    json_path = os.path.join(HERE, "S1_qdata%s.json" % TAG)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    print("KFD1=%s (%s) | KFD2=%s | main_S1>=400 n=%d max_R2/Q2=%.4e (%.1f s)" % (
        kfd1_pass, kfd1_worst, kfd2_pass, int(m_ok.sum()), max_r2_over_q2, rep["wall_s"]
    ), flush=True)
    assert kfd1_pass and kfd2_pass, "KFD1 or KFD2 failed!"


if __name__ == "__main__":
    main()
