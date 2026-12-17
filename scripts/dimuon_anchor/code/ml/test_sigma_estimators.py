"""Target practice for width estimators: they must return a KNOWN sigma.

Institutionalises the lesson from ins_0c1ea6b1: before trusting any width or
resolution estimator, feed it a pure Gaussian whose sigma you set yourself and
check that it comes back. The old `soft_core_sigma` returned half the true width
on exactly this test, and that single bug was responsible for nine failed
validation attempts.

Run: python code/ml/test_sigma_estimators.py
Exit code 0 == all estimators return the truth within tolerance.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.neural_response import soft_core_sigma  # noqa: E402

M0 = 3.0969


def main() -> int:
    rng = np.random.default_rng(11)
    fails = []
    print(f"{'sigma_true':>11s} {'h=win_frac*m0':>15s} {'estimate':>10s} "
          f"{'ratio':>7s}")
    for sigma_true in (0.010, 0.0234, 0.050, 0.100, 0.164):
        m = torch.as_tensor(M0 + rng.normal(0.0, sigma_true, 400_000),
                            dtype=torch.float64)
        # (a) default window: 3% of the mass
        s_default, _ = soft_core_sigma(m, M0)
        # (b) window tied to the expected width (the correct usage)
        s_tied, _ = soft_core_sigma(m, M0, half_width=3.0 * sigma_true)
        r_def = float(s_default) / sigma_true
        r_tied = float(s_tied) / sigma_true
        print(f"{sigma_true*1000:9.1f}MeV {0.03*M0*1000:13.1f}MeV "
              f"{float(s_tied)*1000:8.1f}MeV {r_tied:7.3f}   "
              f"(default-window ratio {r_def:.3f})")
        if not (0.95 <= r_tied <= 1.05):
            fails.append(f"sigma={sigma_true*1000:.1f}MeV tied-window ratio {r_tied:.3f}")
    print()
    if fails:
        print(f"FAIL ({len(fails)})")
        for f in fails:
            print("  -", f)
        return 1
    print("PASS: soft_core_sigma returns a known Gaussian sigma within 5% "
          "when its window is tied to that sigma.")
    print("NOTE: the default window (3% of m0) is only safe when sigma is much "
          "smaller than that window. For wide slices (Upsilon forward) it must be "
          "passed explicitly as half_width = 3*sigma_expected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
