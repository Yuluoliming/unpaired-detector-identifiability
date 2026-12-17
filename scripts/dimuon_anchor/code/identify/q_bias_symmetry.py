"""Testable prediction from the blind-deconvolution symmetry argument.

CLAIM UNDER TEST (lead constraint 2; source: docs/lit/01_identifiability.md §4.1,
Delaigle 2016 p.7: symmetric error + symmetric truth => not identifiable):
  * With only the mass spectrum, the sign of the charge-dependent momentum bias
    q_bias is a gauge direction (A3 family in ambiguity.py).
  * q_bias is an *antisymmetric* term; it is the symmetry-breaking handle.
    With the (explicit, non-trivial) assumption that the truth pT spectra of
    mu+ and mu- are equal, the charge-resolved pT spectra DO see the sign.
  => removing q_bias from the model increases the ambiguity by one dimension
     (the observed charge asymmetry must then be absorbed into unknown
     per-charge truth spectra).

Also records the A1 (Gaussian variance exchange) statistic transition: the exact
log-Gaussian gauge is only approximate for this detector because the response is
multiplicative (log residual has O(sigma) skewness), so it breaks between
n_pairs = 2e4 and 1e6.

Run:
  & "C:\\Program Files\\PyManager\\python.exe" code\\identify\\q_bias_symmetry.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import stats

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))

import identify.ambiguity as A  # noqa: E402


def main() -> int:
    A.N_PAIRS = 1_000_000
    # ---------- A3c: q_bias sign, SAME truth, charge-resolved spectra -------
    p_mass, p_plus, p_minus, ks_plus, ks_minus = [], [], [], [], []
    for seed in range(3):
        cfg1, t1, cfg2, t2 = A.family_a3c(A.N_PAIRS, 1000 + seed)
        r1 = A.SyntheticDetector(cfg1, seed=10 * seed + 1).respond(
            t1, event_ids=t1["event_ids"])
        r2 = A.SyntheticDetector(cfg2, seed=10 * seed + 2).respond(
            t2, event_ids=t2["event_ids"])
        o1, o2 = A.observed(r1, A.N_PAIRS), A.observed(r2, A.N_PAIRS)
        k = stats.ks_2samp(o1["m"], o2["m"])
        p_mass.append(k.pvalue)
        kp = stats.ks_2samp(o1["pt_plus"], o2["pt_plus"])
        p_plus.append(kp.pvalue); ks_plus.append(kp.statistic)
        km = stats.ks_2samp(o1["pt_minus"], o2["pt_minus"])
        p_minus.append(km.pvalue); ks_minus.append(km.statistic)
    print("A3c  SAME truth, q_bias = +4e-4  vs  -4e-4,  n_pairs = 1e6:")
    print(f"  mass spectrum      p_KS = {np.median(p_mass):.4f}   (median of 3 seeds)")
    print(f"  mu+ pT spectrum    p_KS = {np.median(p_plus):.3e}   KS = {np.median(ks_plus):.5f}")
    print(f"  mu- pT spectrum    p_KS = {np.median(p_minus):.3e}   KS = {np.median(ks_minus):.5f}")
    print("  => mass is blind to the sign; charge-resolved pT is not (given equal"
          " truth spectra per charge).")

    # ---------- A1 statistic transition ------------------------------------
    recs = []
    for n in (20000, 100000):
        cfg1, t1, cfg2, t2 = A.family_a1(n, 777)
        r1 = A.SyntheticDetector(cfg1, seed=1).respond(t1, event_ids=t1["event_ids"])
        r2 = A.SyntheticDetector(cfg2, seed=2).respond(t2, event_ids=t2["event_ids"])
        res = A.compare(A.observed(r1, n), A.observed(r2, n), r1, r2)
        print(f"A1 n_pairs={n:>7d}: p_KS_mass={res['p_ks_mass']:.4f}  "
              f"KS={res['ks_mass']:.5f}  n_mass={res['n_mass_A']}  "
              f"sigma_rel_diff={res['sigma_rel_diff']:.4f}")
        note = (f"A1 variance-exchange gauge at reduced stats; KS={res['ks_mass']:.5f}, "
                f"sigma_rel_diff={res['sigma_rel_diff']:.4f}")
        recs.append(A.rec("A1", "none", "p_ks_mass", res["p_ks_mass"], 777, note, n_pairs=n))
        recs.append(A.rec("A1", "none", "sigma_rel_diff", res["sigma_rel_diff"], 777,
                          "A1 at reduced statistics", n_pairs=n))
    recs.append(A.rec("A3c", "none", "p_ks_pt_plus", float(np.median(p_plus)), -1,
                      f"A3c same-truth q_bias sign flip: mu+ pT KS p; "
                      f"mass p={np.median(p_mass):.4f}; KS+={np.median(ks_plus):.5f}",
                      n_pairs=A.N_PAIRS))
    recs.append(A.rec("A3c", "none", "p_ks_pt_minus", float(np.median(p_minus)), -1,
                      f"A3c: mu- pT KS p; KS-={np.median(ks_minus):.5f}",
                      n_pairs=A.N_PAIRS))
    A.append(recs)
    print(f"appended to {A.JSONL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
