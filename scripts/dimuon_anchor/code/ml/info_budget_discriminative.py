"""Discriminative information budget: how many pairs separate two responses?

WHY THIS EXISTS
    `info_budget_curve.py` answers "how many paired events are needed to know a
    32-parameter response". It does not answer the question raised by
    `identifiability_test.json`: if two responses give the *same* mass peak, how
    many pairs are needed before their single-muon resolutions can be told apart?
    The paper's information budget is therefore reported with a scope statement;
    this script supplies the companion curve that answers the discriminating
    question.

DESIGN
    * truth muons: the same generator as the budget curve (isotropic two-body
      decay at the J/psi mass, 3.5-40 GeV acceptance);
    * R_A = the documented truth detector (a0 = 2.0%, |eta| slope 0.30);
    * R_B = R_A with res_a0 scaled by +10%: the injected difference;
    * paired design: both responses act on the *same* muon subset, so what is
      measured is the response difference, not the truth draw;
    * estimator: per-cell core width (the same verified windowed estimator as the
      budget curve); a cell with fewer than 8 muons falls back to the ensemble
      width, which biases T towards zero and therefore makes the answer
      conservative;
    * statistic: T = sum_c w_c log(sigma_hat_B / sigma_hat_A), w_c = truth
      population weight of the cell;
    * null: T from applying R_A twice with independent noise (same subset);
    * Z(n) = |mean_H1(T) - mean_H0(T)| / sd_H0(T).

    n_pairs counts dimuon pairs; every pair contributes two muons, so the
    estimator sees 2 n_pairs rows.

Run:  python code/ml/info_budget_discriminative.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.info_budget_curve import (  # noqa: E402
    ETA_EDGES, N_CELL, PT_EDGES, TRUTH_CFG, cell_index, core_sigma,
    sample_muons,
)

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"
POOL_PAIRS = 1_000_000
LADDER = [16, 32, 64, 128, 256, 512, 1024, 4096, 16384, 65536]
SEEDS = 16
INJECTED = 0.10                       # +10% on the multiple-scattering floor
MIN_CELL_MUONS = 8

R_A = TRUTH_CFG
R_B = TRUTH_CFG.replaced(res_a0=TRUTH_CFG.res_a0 * (1.0 + INJECTED))


def respond(kin, cfg, seed):
    from otus_core import SyntheticDetector
    det = SyntheticDetector(cfg, seed=seed)
    return det.respond({"pt": kin["pt"], "eta": kin["eta"], "phi": kin["phi"],
                        "q": kin["q"]}, event_ids=np.arange(kin["pt"].size))["resid_pt"]


def per_cell_sigma(a, cell, ens_fallback):
    """Per-cell core width; sparse cells fall back to the ensemble width."""
    out = np.full(N_CELL, ens_fallback)
    for c in range(N_CELL):
        sel = cell == c
        if int(sel.sum()) >= MIN_CELL_MUONS:
            out[c] = core_sigma(a[sel])
    return out


def statistic(sig_b, sig_a, w):
    ok = np.isfinite(sig_b) & np.isfinite(sig_a) & (sig_b > 0) & (sig_a > 0)
    if not np.any(ok):
        return 0.0
    return float(np.sum(w[ok] * np.log(sig_b[ok] / sig_a[ok])) / np.sum(w[ok]))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    pt, eta, phi, q = sample_muons(POOL_PAIRS, seed=12345)
    pool = {"pt": pt, "eta": eta, "phi": phi, "q": q}
    cell = cell_index(pool["pt"], pool["eta"])
    pop = np.array([(cell == c).sum() for c in range(N_CELL)], dtype=np.float64)
    w = pop / pop.sum()

    a_A = respond(pool, R_A, seed=999)
    a_B = respond(pool, R_B, seed=998)
    sig_A = per_cell_sigma(a_A, cell, core_sigma(a_A))
    sig_B = per_cell_sigma(a_B, cell, core_sigma(a_B))
    t_true = statistic(sig_B, sig_A, w)
    print(f"pool: {pool['pt'].size:,} muons; injected +{INJECTED*100:.0f}% on res_a0; "
          f"realised weighted log-shift = {t_true:.4f} "
          f"(log(1.10) = {np.log(1.10):.4f})")

    rows = []
    print(f"\n{'n_pairs':>8s} {'n_muons':>9s} {'mean_H1':>9s} {'sd_H0':>9s} "
          f"{'Z':>7s} {'mean_H0':>9s}")
    for n in LADDER:
        t0, t1 = [], []
        for s in range(SEEDS):
            rng = np.random.default_rng(7000 + s)
            idx = rng.integers(0, pool["pt"].size, size=2 * n)
            sub = {k: v[idx] for k, v in pool.items()}
            c = cell[idx]
            # three independent noise realisations on the same subset:
            #   A   -- R_A, noise seed 1000+s   (common arm)
            #   A2  -- R_A, noise seed 2000+s   (null arm)
            #   B   -- R_B, noise seed 3000+s   (signal arm)
            a1 = respond(sub, R_A, seed=1000 + s)
            a2 = respond(sub, R_A, seed=2000 + s)
            b1 = respond(sub, R_B, seed=3000 + s)
            ens1, ens2, ensb = core_sigma(a1), core_sigma(a2), core_sigma(b1)
            s1 = per_cell_sigma(a1, c, ens1)
            s2 = per_cell_sigma(a2, c, ens2)
            sb = per_cell_sigma(b1, c, ensb)
            t0.append(statistic(s2, s1, w))
            t1.append(statistic(sb, s1, w))
        t0, t1 = np.array(t0), np.array(t1)
        sd0 = float(t0.std(ddof=1))
        z = float(abs(t1.mean() - t0.mean()) / sd0) if sd0 > 0 else float("inf")
        rows.append({"n_pairs": n, "n_muons": 2 * n,
                     "mean_T_h1": float(t1.mean()),
                     "se_T_h1": float(t1.std(ddof=1) / np.sqrt(t1.size)),
                     "mean_T_h0": float(t0.mean()), "sd_T_h0": sd0, "z": z,
                     "seeds": SEEDS})
        print(f"{n:8d} {2*n:9d} {t1.mean():9.4f} {sd0:9.4f} {z:7.2f} {t0.mean():9.4f}")

    def first_at(level):
        for r in rows:
            if r["z"] >= level:
                return r["n_pairs"]
        return None

    n3, n5 = first_at(3.0), first_at(5.0)
    print(f"\n10% response difference separated at 3 sigma by n_pairs = {n3}")
    print(f"10% response difference separated at 5 sigma by n_pairs = {n5}")

    report = {
        "question": "how many dimuon pairs separate two responses that give the "
                    "same mass peak?",
        "statistic": "T = sum_c w_c log(sigma_hat_B / sigma_hat_A) over 16 cells; "
                     "sparse cells (<8 muons) fall back to the ensemble width, "
                     "which biases T towards 0",
        "injected_res_a0_shift": INJECTED,
        "realised_weighted_log_shift": t_true,
        "log_1p10": float(np.log(1.10)),
        "truth_detector_A": R_A.to_dict(),
        "truth_detector_B": R_B.to_dict(),
        "pt_edges": PT_EDGES.tolist(), "eta_edges": ETA_EDGES.tolist(),
        "pool_pairs": POOL_PAIRS, "pool_muons": int(pool["pt"].size),
        "seeds": SEEDS, "rows": rows,
        "n_pairs_for_3sigma": n3, "n_pairs_for_5sigma": n5,
        "caveats": [
            "synthetic truth: the detector parameters are a documented admissible "
            "choice, not a CMS measurement",
            "paired design: both responses see the same muons, so this is the "
            "response difference, not the data-driven truth difference",
            "the null width is estimated from 16 noise realisations, so Z carries "
            "a ~18% relative uncertainty",
            "the injected difference is on the multiple-scattering floor, so the "
            "realised shift is below 10% wherever the linear term dominates",
        ],
    }
    (OUT / "info_budget_discriminative.json").write_text(
        json.dumps(report, indent=1), encoding="utf-8")
    print(f"wrote {OUT/'info_budget_discriminative.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
