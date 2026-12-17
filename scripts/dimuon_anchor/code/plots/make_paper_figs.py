"""Regenerate the paper's closure figures in the OTUS reference style.

Data (black solid) versus Simulator signal + fitted combinatorial background
(deep-sky-blue dashed), ratio panel underneath -- the layout of
`ratioPlotSingle` in the reference `plot_utils.py`.

The background is drawn as samples from the fitted quadratic so that the
"simulator" curve is histogrammed the same way as the data; adding it bin by bin
after histogramming would break the reference layout.

Run:  python code/plots/make_paper_figs.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from otus_core import RESONANCES  # noqa: E402
from ml.fastsim import FastSimulator  # noqa: E402
from plots.paper_plots import (ANCHOR_FIT_WINDOW, HISTS,  # noqa: E402
                            build_region, fit_data_background)
from plots.refplots import ratio_plot_single  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "figures" / "paper"
CKPT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v26_meanlim.pt"


def draw_from_poly(coef_x0, popt, n, lo, hi, rng):
    """Sample from a clipped quadratic background between lo and hi."""
    b0, b1, b2 = popt[3], popt[4], popt[5]
    x = np.linspace(lo, hi, 2000)
    d = x - coef_x0
    w = np.clip(b0 + b1 * d + b2 * d * d, 0.0, None)
    if w.sum() <= 0:
        return np.zeros(0)
    w /= w.sum()
    cdf = np.cumsum(w)
    u = rng.random(n)
    return np.interp(u, cdf, x)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    sim = FastSimulator(str(CKPT), device="cpu", seed=2024)
    rng = np.random.default_rng(2024)
    summary = {}
    print("training set: J/psi + Z;  Upsilon(1S) held out")
    for region in ("jpsi", "psi2s", "ups1s"):
        d, s = build_region(sim, region, 200_000, seed=3000)
        m0 = RESONANCES[region].mass
        lo, hi = ANCHOR_FIT_WINDOW[region]
        edges_ds = np.load(HISTS)[f"m_edges_{region}"]
        centers = 0.5 * (edges_ds[:-1] + edges_ds[1:])
        hd = np.histogram(d["m"], bins=edges_ds)[0].astype(float)
        fb = fit_data_background(hd, centers, lo, hi)
        if fb is None:
            print(f"  {region}: background fit failed, skipped")
            continue
        bg_counts, popt = fb
        x0 = float(centers[(centers >= lo) & (centers <= hi)].mean())
        n_bg = max(int(np.sum(np.interp(centers, centers, bg_counts)
                              * ((centers >= lo) & (centers <= hi)))), 1)
        bg_samples = draw_from_poly(x0, popt, n_bg, lo, hi, rng)

        # normalise the signal to the background-subtracted data yield
        in_win = (d["m"] >= lo) & (d["m"] <= hi)
        sig_data = (hd - bg_counts)[(centers >= lo) & (centers <= hi)].sum()
        hp = np.histogram(s["m"], bins=edges_ds)[0].astype(float)
        sig_sim = hp[(centers >= lo) & (centers <= hi)].sum()
        scale = max(sig_data, 1.0) / max(sig_sim, 1.0)
        n_target = int(round(s["m"].size * scale))
        sim_samples = rng.choice(s["m"], max(n_target, 1),
                                 replace=n_target > s["m"].size)

        pred = np.concatenate([sim_samples, bg_samples])
        bins = np.linspace(lo, hi, 51)
        name = f"refstyle_simulator_data_{region}_mass"
        png, pdf, st = ratio_plot_single(
            d["m"], pred, bins, (lo, hi), (0, 0), (0.4, 1.6),
            r"$M_{\mu\mu}$ [GeV/$c^2$]", name,
            label_true="Ground truth: data",
            label_pred="Simulator + fitted bkg",
            logy=False)
        summary[name] = {**st, "region": region,
                         "held_out": region != "jpsi"}
        print(f"  {name}: median {st['median_ratio']:.3f}  "
              f"chi2/ndf {st['chi2_ndf']:.1f}  bins {st['n_bins']}")
    (OUT / "refstyle_index.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8")
    print(f"wrote {len(summary)} reference-style figures into {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


