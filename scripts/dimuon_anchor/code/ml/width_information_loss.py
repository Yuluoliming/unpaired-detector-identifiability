"""How much information does a per-cell width throw away?

The paper's benchmark compares models on the per-cell core width. That summary is
the input to the comparison, so the claim "capacity is not the constraint" is
conditional on it. This measures the size of the condition by asking whether the
shape of the mass line shape carries information the width does not.

Method
    For every anchor cell take the background-subtracted mass distribution, form the
    standardised residual (m - mean)/sd inside +-3 sd, and compute its skewness and
    excess kurtosis. A Gaussian has both zero. If these numbers are constant across
    cells, a width-plus-Gaussian model loses nothing and the claim generalises. If
    they vary systematically with |eta| or pT, the width discards real structure and
    the claim has to be scoped.

Run:  python code/ml/width_information_loss.py
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from measure_anchor import ETA_EDGES, PT_EDGES  # noqa: E402

NPZ = ROOT / "work" / "hists" / "anchor_mass_hists.npz"
OUT = ROOT / "results" / "ml" / "width_information_loss.json"
RES = ("jpsi", "psi2s", "ups1s")


def cell_shape(counts, edges, n_sig=3.0):
    """Skewness and excess kurtosis of the background-subtracted core."""
    c = counts.astype(float)
    centres = 0.5 * (edges[:-1] + edges[1:])
    nz = c > 0
    if nz.sum() < 20:
        return None
    peak = centres[np.argmax(c)]
    # crude quadratic background from the outer thirds of the window
    lo, hi = edges[0], edges[-1]
    outer = (centres < lo + 0.25 * (hi - lo)) | (centres > hi - 0.25 * (hi - lo))
    if outer.sum() < 10:
        return None
    coef = np.polyfit(centres[outer], c[outer], 2)
    bg = np.maximum(np.polyval(coef, centres), 0.0)
    sig = c - bg
    # core window around the peak using the background-subtracted width
    m = np.sum(centres * sig) / max(np.sum(sig), 1e-12)
    var = np.sum((centres - m) ** 2 * sig) / max(np.sum(sig), 1e-12)
    sd = np.sqrt(max(var, 1e-12))
    core = np.abs(centres - m) < n_sig * sd
    w = np.clip(sig * core, 0.0, None)
    if w.sum() < 20:
        return None
    z = (centres - m) / sd
    mu1 = np.sum(z * w) / np.sum(w)
    mu2 = np.sum((z - mu1) ** 2 * w) / np.sum(w)
    if mu2 <= 0:
        return None
    mu3 = np.sum((z - mu1) ** 3 * w) / np.sum(w)
    mu4 = np.sum((z - mu1) ** 4 * w) / np.sum(w)
    return float(mu3 / mu2 ** 1.5), float(mu4 / mu2 ** 2 - 3.0)


def main() -> int:
    z = np.load(NPZ)
    rows = []
    for reg in RES:
        key = f"h_{reg}"
        if key not in z:
            continue
        h = z[key]
        medges = z[f"m_edges_{reg}"] if f"m_edges_{reg}" in z else z["m_edges_jpsi"]
        for ie in range(h.shape[1]):
            for ip in range(h.shape[2]):
                counts = h[:, ie, ip]
                if counts.sum() < 2000:
                    continue
                r = cell_shape(counts, medges)
                if r is None:
                    continue
                rows.append({"region": reg, "ieta": ie, "ipt": ip,
                             "eta": float(0.5 * (ETA_EDGES[ie] + ETA_EDGES[ie + 1])),
                             "pt": float(0.5 * (PT_EDGES[ip] + PT_EDGES[ip + 1])),
                             "skew": r[0], "excess_kurtosis": r[1]})

    print(f"{len(rows)} cells usable\n")
    print(f"{'region':6s} {'|eta|':>6s} {'pT':>7s} {'skew':>8s} {'ex.kurt':>9s}")
    for r in rows:
        print(f"{r['region']:6s} {r['eta']:6.2f} {r['pt']:7.1f} "
              f"{r['skew']:8.3f} {r['excess_kurtosis']:9.3f}")

    k = np.array([r["excess_kurtosis"] for r in rows])
    s = np.array([r["skew"] for r in rows])
    print(f"\n  excess kurtosis: median {np.median(k):+.3f}  range {k.min():+.3f} to {k.max():+.3f}")
    print(f"  skewness       : median {np.median(s):+.3f}  range {s.min():+.3f} to {s.max():+.3f}")

    # does the shape vary systematically with the cell coordinates?
    eta = np.array([r["eta"] for r in rows])
    pt = np.array([r["pt"] for r in rows])
    if len(rows) > 5:
        ck_e = np.corrcoef(eta, k)[0, 1]
        ck_p = np.corrcoef(np.log(pt), k)[0, 1]
        cs_e = np.corrcoef(eta, s)[0, 1]
        print(f"  corr(excess kurtosis, |eta|) = {ck_e:+.2f}")
        print(f"  corr(excess kurtosis, log pT) = {ck_p:+.2f}")
        print(f"  corr(skewness, |eta|) = {cs_e:+.2f}")
    else:
        ck_e = ck_p = cs_e = float("nan")

    spread = float(k.max() - k.min()) if k.size else 0.0
    verdict = ("the line-shape shape varies across cells, so a width-only summary discards "
               "information and the capacity claim must be scoped to that summary"
               if spread > 0.3 else
               "the shape is nearly constant across cells, so a width-plus-Gaussian model "
               "loses little and the capacity claim is not an artefact of the summary")
    rep = {"n_cells": len(rows),
           "excess_kurtosis_median": float(np.median(k)) if k.size else None,
           "excess_kurtosis_range": [float(k.min()), float(k.max())] if k.size else None,
           "skew_median": float(np.median(s)) if s.size else None,
           "corr_kurt_eta": None if np.isnan(ck_e) else float(ck_e),
           "corr_kurt_logpt": None if np.isnan(ck_p) else float(ck_p),
           "corr_skew_eta": None if np.isnan(cs_e) else float(cs_e),
           "spread_of_kurtosis": spread,
           "verdict": verdict,
           "rows": rows}
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\n  {verdict}\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
