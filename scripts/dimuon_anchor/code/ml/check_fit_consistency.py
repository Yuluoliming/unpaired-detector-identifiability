"""Reproduce the ANCHOR sigma values with the validation fitter.

The anchor table (results/anchoring/summary.json) was produced by
code/measure_anchor.py with a Gaussian + QUADRATIC background. The validation
harness initially used a LINEAR background and returned ~100-154 MeV for
Upsilon(1S) slices where the anchor says 64.7 MeV -- a factor ~2 disagreement
between two fittings of the SAME data. That is an estimator mismatch, not a
model result, and it invalidates any closure number built on it.

This script fits the SAME stored histograms with the SAME windows using
validate_perbin.fit_peak and prints anchor vs reproduced sigma. Agreement here is
the pre-condition for trusting any per-bin closure test.

Run: python code/ml/check_fit_consistency.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.validate_perbin import fit_peak, ETA_EDGES, PT_EDGES  # noqa: E402

# agreement tolerance between two fitters on the SAME histogram.
# This is not the closure acceptance band.
TOL = 0.05

HISTS = Path(r"D:\otus_program_data\dimuon_anchor\hists") / "anchor_mass_hists.npz"
SUMMARY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json"
FIT_WINDOWS = {
    "jpsi": (2.60, 3.55), "psi2s": (3.50, 4.05),
    "ups1s": (9.10, 9.86), "ups2s": (9.92, 10.18), "z": (76.0, 106.0),
}


def bin_of(v, edges, nmax):
    return int(np.clip(np.searchsorted(edges, v, side="right") - 1, 0, nmax - 1))


def main() -> int:
    summ = json.loads(SUMMARY.read_text(encoding="utf-8"))
    hz = np.load(HISTS)
    print(f"{'region':7s} {'|eta|':11s} {'pT':13s} {'anchor':>9s} {'repro':>9s} "
          f"{'ratio':>7s}")
    ratios = []
    per_slice = []
    for region, spec in summ["regions"].items():
        key = f"h_{region}"
        if key not in hz:
            continue
        h = hz[key]
        edges = hz[f"m_edges_{region}"]
        centers = 0.5 * (edges[:-1] + edges[1:])
        lo, hi = FIT_WINDOWS[region]
        m0 = centers[np.argmax(np.asarray(h).sum(axis=(1, 2)))]
        for s in spec["slices"]:
            if not s.get("usable") or s["n_window"] < 20_000:
                continue
            ie = bin_of(0.5 * (s["abseta"][0] + s["abseta"][1]), ETA_EDGES, 4)
            ip = bin_of(0.5 * (s["apt"][0] + s["apt"][1]), PT_EDGES, 5)
            counts = h[:, ie, ip].astype(np.float64)
            if counts.sum() < 5000:
                continue
            r = fit_peak(counts, centers, lo, hi, m0)
            if r is None:
                print(f"{region:7s} {s['abseta'][0]:.1f}-{s['abseta'][1]:.1f}  "
                      f"{s['apt'][0]:5.1f}-{s['apt'][1]:6.1f}  fit failed")
                continue
            a = s["fit"]["sigma"]
            ratio = r["sigma"] / a
            ratios.append(ratio)
            print(f"{region:7s} {s['abseta'][0]:.1f}-{s['abseta'][1]:.1f}  "
                  f"{s['apt'][0]:5.1f}-{s['apt'][1]:6.1f} {a*1000:9.2f} "
                  f"{r['sigma']*1000:9.2f} {ratio:7.3f}")
            per_slice.append({"region": region, "abseta": s["abseta"], "apt": s["apt"],
                              "anchor_MeV": a * 1000, "repro_MeV": r["sigma"] * 1000,
                              "ratio": ratio})
    if ratios:
        r = np.array(ratios)
        print(f"\nn={len(r)}  median ratio={np.median(r):.3f}  "
              f"max|ratio-1|={np.max(np.abs(r-1)):.3f}")
        ok = np.abs(r - 1) <= TOL
        print(f"within {TOL*100:.0f}%: {ok.sum()}/{len(r)}")
        out = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fit_consistency.json"
        out.write_text(json.dumps({
            "n_slices": int(len(r)),
            "tolerance": TOL,
            "median_ratio": float(np.median(r)),
            "max_abs_dev": float(np.max(np.abs(r - 1))),
            "n_within_tolerance": int(ok.sum()),
            "per_slice": per_slice,
            "note": ("a re-fit of the stored anchor histograms with the validation "
                     "fitter, not a re-measurement of the data"),
        }, indent=1), encoding="utf-8")
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
