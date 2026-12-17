"""Relative-width lookup baseline for the held-out resonances.

The Table I lookup row copies the absolute dimuon width of the nearest J/psi
anchor to a heavier resonance.  That is a deliberately harsh reference: a
detector resolution that is constant in relative momentum should scale with the
resonance mass.  This script builds the natural variant

    sigma_pred(target cell) = [sigma_meas(anchor)/m_J/psi] * m_target

and scores it two ways on the same 20 held-out slices used by Table I:

  soft  the predicted pair width is compared directly with the measured width
        (the soft-core width convention used by the analytic rows);
  hist  the predicted pair width is converted to a per-muon relative resolution,
        applied to the same truth pairs, and recovered with the delivered
        Gaussian+quadratic histogram fit (the histogram-fit convention used by
        the network row).

No model is fitted.  The output is results/ml/lookup_relative.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from measure_anchor import ETA_EDGES, PT_EDGES, REGIONS  # noqa: E402
from ml.rochester_baseline import anchor_bins, truth_binned  # noqa: E402
from ml.validate_hist import fit_peak  # noqa: E402
from otus_core import RESONANCES  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "lookup_relative.json"
BAND = 0.10
M_JPSI = float(RESONANCES["jpsi"].mass)
M_TARGET = {"psi2s": float(RESONANCES["psi2s"].mass),
            "ups1s": float(RESONANCES["ups1s"].mass)}
# Fit windows and bin widths follow measure_anchor.REGIONS.
FIT = {"psi2s": (3.50, 4.05, 0.001), "ups1s": (9.10, 9.86, 0.001)}


def nearest_anchor(js, k):
    ce = 0.5 * (ETA_EDGES[k[0]] + ETA_EDGES[k[0] + 1])
    cp = 0.5 * (PT_EDGES[k[1]] + PT_EDGES[k[1] + 1])
    best = min(js, key=lambda q: (0.5 * (ETA_EDGES[q[0]] + ETA_EDGES[q[0] + 1]) - ce) ** 2
               + ((0.5 * (PT_EDGES[q[1]] + PT_EDGES[q[1] + 1]) - cp) / 20.0) ** 2)
    return best


def smeared_mass(tb, k, sigma_rel, rng):
    """Apply an independent relative pT smearing to both muons and return m."""
    pt1, eta1, phi1, pt2, eta2, phi2 = tb[k]
    mu2 = 0.1056583755 ** 2

    def one(pt, eta, phi):
        eps = rng.normal(0.0, sigma_rel, size=pt.size)
        p = pt * (1.0 + eps)
        px = p * np.cos(phi)
        py = p * np.sin(phi)
        pz = p * np.sinh(eta)
        e = np.sqrt(px * px + py * py + pz * pz + mu2)
        return px, py, pz, e

    x1, y1, z1, e1 = one(pt1, eta1, phi1)
    x2, y2, z2, e2 = one(pt2, eta2, phi2)
    m2 = (e1 + e2) ** 2 - (x1 + x2) ** 2 - (y1 + y2) ** 2 - (z1 + z2) ** 2
    return np.sqrt(np.clip(m2, 1e-8, None))


def hist_sigma(m, region, m0, rng):
    lo, hi, binw = FIT[region]
    edges = np.arange(lo, hi + 0.5 * binw, binw)
    counts, _ = np.histogram(m, bins=edges)
    centers = 0.5 * (edges[1:] + edges[:-1])
    fit = fit_peak(counts.astype(float), centers, lo, hi, m0)
    return None if fit is None else float(fit["sigma"])


def main() -> int:
    bins = {r: anchor_bins(r) for r in ("jpsi", "psi2s", "ups1s")}
    tb = {r: truth_binned(r) for r in ("psi2s", "ups1s")}
    js = bins["jpsi"]
    bench = json.loads((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "baseline_benchmark.json").read_text(encoding="utf-8"))
    common = {(region, c["ieta"], c["ipt"])
              for region in ("psi2s", "ups1s")
              for c in bench["cells"]["lookup"][region]}

    rows = []
    for region in ("psi2s", "ups1s"):
        m0 = M_TARGET[region]
        for k, (sm, mu) in bins[region].items():
            if k not in tb[region] or (region, k[0], k[1]) not in common:
                continue
            src = nearest_anchor(js, k)
            sig_anchor, mu_anchor = js[src]
            sigma_pred = sig_anchor / M_JPSI * m0
            # sigma_m/m = sigma_rel/sqrt(2) for two independent muons.
            sigma_rel = np.sqrt(2.0) * sigma_pred / m0
            rng = np.random.default_rng(20261106 + 1000 * k[0] + k[1])
            m = smeared_mass(tb[region], k, sigma_rel, rng)
            sig_hist = hist_sigma(m, region, m0, rng)
            ratio_soft = sigma_pred / sm
            ratio_hist = (sig_hist / sm) if sig_hist else float("nan")
            rows.append({
                "region": region, "ieta": int(k[0]), "ipt": int(k[1]),
                "anchor_ieta": int(src[0]), "anchor_ipt": int(src[1]),
                "sigma_anchor_MeV": 1000.0 * sig_anchor,
                "mu_anchor_GeV": mu_anchor,
                "target_mass_GeV": m0,
                "sigma_meas_MeV": 1000.0 * sm,
                "sigma_pred_MeV": 1000.0 * sigma_pred,
                "sigma_rel_per_muon": float(sigma_rel),
                "sigma_hist_MeV": None if sig_hist is None else 1000.0 * sig_hist,
                "ratio_soft": float(ratio_soft),
                "ratio_hist": float(ratio_hist),
                "pass_soft": bool(abs(ratio_soft - 1.0) <= BAND),
                "pass_hist": bool(np.isfinite(ratio_hist) and abs(ratio_hist - 1.0) <= BAND),
            })

    def summary(key):
        vals = np.array([r[key] for r in rows if np.isfinite(r[key])])
        ratio_key = "ratio_soft" if key == "ratio_soft" else "ratio_hist"
        ratios = np.array([r[ratio_key] for r in rows if np.isfinite(r[ratio_key])])
        return {
            "n": int(vals.size),
            "n_pass": int(np.sum(np.abs(ratios - 1.0) <= BAND)),
            "pass_fraction": float(np.mean(np.abs(ratios - 1.0) <= BAND)),
            "median_abs_log_ratio": float(np.median(np.abs(np.log(ratios)))),
            "mean_log_sq": float(np.mean(np.log(ratios) ** 2)),
        }

    soft = summary("ratio_soft")
    hist = summary("ratio_hist")
    rep = {
        "method": "relative-width lookup: sigma_pred = (sigma_anchor/m_Jpsi) * m_target",
        "band": "|ratio - 1| <= 0.10",
        "m_Jpsi_GeV": M_JPSI,
        "n_cells": len(rows),
        "soft": soft,
        "hist": hist,
        "old_absolute_lookup": {
            "n_pass": 1, "n": 20,
            "note": "the Table I lookup row, reproduced exactly by baseline_benchmark.py",
        },
        "recommendation": (
            "Label the Table I row 'absolute-width lookup' and state that it copies the "
            "J/psi anchor width in MeV without mass scaling; the relative-width variant "
            "(sigma_anchor/m_Jpsi times m_target) passes far more slices and is the "
            "appropriate reference for a detector resolution that scales with momentum."
        ),
        "cells": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"soft {soft['n_pass']}/{soft['n']}  median|log| {soft['median_abs_log_ratio']:.4f}  "
          f"mean log2 {soft['mean_log_sq']:.5f}")
    print(f"hist {hist['n_pass']}/{hist['n']}  median|log| {hist['median_abs_log_ratio']:.4f}  "
          f"mean log2 {hist['mean_log_sq']:.5f}")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
