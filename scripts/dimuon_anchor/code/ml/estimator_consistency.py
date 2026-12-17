"""How tight must the tail prior be for the two width estimators to agree?

THE PROBLEM IN ONE SENTENCE
---------------------------
Training minimises (log sigma_objective / sigma_anchor)^2 with
sigma_objective = soft_core_sigma (a Gaussian-weighted iterated moment), while
the anchor and the validation both use fit_peak (a Gaussian + quadratic
background FIT). If those two functionals of the same sample disagree, the
optimiser can drive the training loss to 0.02 while the fit-based check reports
the width 2.4x too large -- which is exactly what happened (ins_5efe9411).

This script measures the disagreement directly. It builds mass spectra whose
tail structure is a Gaussian scale mixture
    (1 - f) * N(0, sigma0)  +  f * N(0, r * sigma0)
puts them on the anchor's own binning and background level, and reports
    ratio = soft_core_sigma / fit_peak_sigma
for a grid of (f, r). ratio == 1 means the objective and the acceptance test are
measuring the same thing.

Run: python code/ml/estimator_consistency.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.neural_response import soft_core_sigma  # noqa: E402
from ml.validate_perbin import fit_peak  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"
HISTS = Path(r"D:\otus_program_data\dimuon_anchor\hists") / "anchor_mass_hists.npz"
M0 = 3.096900            # J/psi
FIT_WINDOW = (2.60, 3.55)
SIGMA0 = 0.0234          # anchor core width, |eta| 0-0.6, pT 8-15 GeV
N_SIGNAL = 400_000
F_GRID = (0.0, 0.02, 0.05, 0.08, 0.12, 0.20)
R_GRID = (1.5, 2.0, 3.0, 5.0)


def anchor_background():
    hz = np.load(HISTS)
    edges = hz["m_edges_jpsi"]
    h = hz["h_jpsi"][:, 0, 2].astype(np.float64)     # |eta| 0-0.6, pT 8-15
    k = max(3, len(h) // 8)
    return edges, float(np.median(np.r_[h[:k], h[-k:]]))


def build(f, r, rng):
    n_tail = int(round(N_SIGNAL * f))
    n_core = N_SIGNAL - n_tail
    core = rng.normal(0.0, SIGMA0, n_core)
    tail = rng.normal(0.0, SIGMA0 * r, n_tail) if n_tail else np.empty(0)
    return M0 + np.concatenate([core, tail])


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    edges, bkg_per_bin = anchor_background()
    centers = 0.5 * (edges[:-1] + edges[1:])
    print(f"anchor binning: {len(edges)-1} bins over [{edges[0]:.2f},{edges[-1]:.2f}] GeV")
    print(f"background level: {bkg_per_bin:.0f} counts/bin   sigma0 = {SIGMA0*1000:.1f} MeV\n")
    print(f"{'f_tail':>7s} {'r':>5s} {'soft_core':>10s} {'fit_sigma':>10s} "
          f"{'ratio':>7s} {'dev%':>7s}")

    rows = []
    rng = np.random.default_rng(7)
    for f in F_GRID:
        for r in (R_GRID if f > 0 else (1.0,)):
            m = build(f, r, rng)
            # objective-side statistic (tail-blind)
            s_obj, _ = soft_core_sigma(torch.as_tensor(m, dtype=torch.float64), M0)
            # acceptance-side statistic (fit with background, as the anchor does)
            counts = np.histogram(m, bins=edges)[0].astype(np.float64)
            counts = counts + rng.poisson(bkg_per_bin, counts.size)
            fit = fit_peak(counts, centers, *FIT_WINDOW, M0)
            s_fit = fit["sigma"] if fit else float("nan")
            ratio = float(s_obj) / s_fit if s_fit and np.isfinite(s_fit) else float("nan")
            rows.append({"f_tail": f, "r": r, "soft_core_MeV": float(s_obj) * 1000,
                         "fit_sigma_MeV": s_fit * 1000, "ratio": ratio,
                         "dev_pct": 100.0 * (ratio - 1.0)})
            print(f"{f:7.2f} {r:5.1f} {float(s_obj)*1000:10.2f} {s_fit*1000:10.2f} "
                  f"{ratio:7.3f} {100*(ratio-1):7.2f}")

    ok = [x for x in rows if abs(x["dev_pct"]) <= 3.0]
    print(f"\ncombinations where the two estimators agree within 3%: {len(ok)}")
    for x in ok:
        print(f"   f_tail={x['f_tail']:.2f}  r={x['r']:.1f}  dev={x['dev_pct']:+.2f}%")
    worst = max(rows, key=lambda x: abs(x["dev_pct"]))
    print(f"\nworst disagreement: f_tail={worst['f_tail']:.2f} r={worst['r']:.1f} "
          f"-> {worst['dev_pct']:+.1f}%  (soft_core {worst['soft_core_MeV']:.1f} MeV vs "
          f"fit {worst['fit_sigma_MeV']:.1f} MeV)")
    print("\nINTERPRETATION: the objective is faithful only when the tail weight and "
          "the tail scale ratio are small enough that the fitted width is set by the "
          "core. Anything outside that region lets the optimiser satisfy the "
          "tail-blind objective while the fitted width runs away.")

    (OUT / "estimator_consistency.json").write_text(
        json.dumps({"sigma0_GeV": SIGMA0, "n_signal": N_SIGNAL,
                    "background_per_bin": bkg_per_bin, "rows": rows,
                    "agree_within_3pct": ok}, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT/'estimator_consistency.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
