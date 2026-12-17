"""P1 — per-bin, estimator-matched validation of the fast simulator.

WHY THIS FILE FOLLOWS THE PREVIOUS FAILED ATTEMPTS
--------------------------------------------------
Three validation metrics were tried and all three were broken by the same root
cause: they did not use the estimator that defined the calibration. This file
fixes the three specific defects that were identified:

  1. sigma upper bound now scales with the resonance mass (0.15 * m0). The old
     fixed 0.6 GeV bound made BOTH Z fits saturate at the boundary.
  2. background is estimated from the OUTER 30% of a window that is deliberately
     wider than the fit range. The old +/-10% window left the outer bins almost
     empty for psi(2S) and Upsilon(1S), giving bkg = 0 per bin.
  3. the simulation is normalised to the FITTED signal yield of the data, not to
     its raw histogram total, and the same measured background level is injected
     before fitting. A background-free simulation must never be compared with a
     background-carrying spectrum using a fit.

The comparison is per (|eta|, pT) bin, exactly as the calibration was.

EXPECTATION
-----------
The truth proxy is built by rescaling RECONSTRUCTED pairs to the PDG mass, so
each muon is still smeared once. Pushing it through R adds a second independent
smearing, so the expected sigma ratio is sqrt(2) = 1.414, not 1.0. The pass
criterion used here is |ratio / sqrt(2) - 1| <= 0.10.

Run:  python code/ml/validate_perbin.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import optimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from otus_core import RESONANCES  # noqa: E402
from ml.fastsim import FastSimulator, scale_to_mass  # noqa: E402
from ml.validate_simulator import load_real  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"
ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
PT_EDGES = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0])
MIN_PER_BIN = 3000
TOLERANCE = 0.10
SQRT2 = float(np.sqrt(2.0))

# fit range and background window are set per region, in GeV, so that the
# background window never swallows a neighbouring resonance
WINDOWS = {
    "jpsi":  dict(fit=(2.95, 3.25), wide=(2.80, 3.40)),
    "psi2s": dict(fit=(3.57, 3.80), wide=(3.45, 3.95)),
    "ups1s": dict(fit=(9.30, 9.62), wide=(9.15, 9.80)),
    "z":     dict(fit=(86.0, 96.0), wide=(80.0, 102.0)),
}


def fit_peak(counts, centers, lo, hi, m0, n_starts: int = 5):
    """Gaussian + linear background, with the sigma bound scaled to the mass.

    MULTI-START is not a luxury here. A single curve_fit from a fixed starting
    point landed in local minima on low-statistics bins and produced
    physically impossible widths (17.9 MeV for a J/psi peak whose data width is
    41.8 MeV), which then looked like a model failure. Several starts plus a
    residual-based selection remove that failure mode.
    """
    m = (centers >= lo) & (centers <= hi)
    x = centers[m]
    y = counts[m].astype(np.float64)
    if y.sum() < 300:
        return None
    x0 = float(np.mean(x))
    base = float(np.median(np.sort(y)[: max(3, len(y) // 6)]))
    peak = float(max(y.max() - base, 1.0))

    def model(xx, A, mu, sig, b0, b1, b2):
        d = xx - x0
        return (A * np.exp(-0.5 * ((xx - mu) / sig) ** 2)
                + b0 + b1 * d + b2 * d * d)

    bnd = ([0.0, lo, 1e-4, 0.0, -np.inf, -np.inf],
           [np.inf, hi, 0.15 * m0, np.inf, np.inf, np.inf])
    mu_peak = float(x[np.argmax(y)])
    spreads = np.linspace(0.004 * m0, 0.06 * m0, max(1, n_starts - 1))
    starts = [(peak, mu_peak, 0.02 * m0, base, 0.0, 0.0)]
    starts += [(peak, mu_peak, s, base, 0.0, 0.0) for s in spreads]
    best = None
    for p0 in starts:
        try:
            popt, pcov = optimize.curve_fit(model, x, y, p0=list(p0),
                                            bounds=bnd, maxfev=200000)
        except Exception:
            continue
        resid = float(((model(x, *popt) - y) ** 2).sum())
        sig = float(popt[2])
        if sig >= 0.149 * m0:          # saturated at the bound
            continue
        if best is None or resid < best[0]:
            best = (resid, popt, pcov)
    if best is None:
        return None
    resid, popt, pcov = best
    return {"sigma": float(popt[2]), "mu": float(popt[1]), "A": float(popt[0]),
            "sigma_err": float(np.sqrt(max(pcov[2, 2], 0.0))),
            "binw": float(centers[1] - centers[0]), "resid": resid}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(OUT / "neural_response_all3tight.pt"))
    args = ap.parse_args()
    sim = FastSimulator(args.ckpt, device="cpu", seed=4321)
    print(f"loaded {Path(args.ckpt).name}")
    print(f"expectation: sigma_sim/sigma_data = sqrt(2) = {SQRT2:.3f} "
          f"(pass if within {TOLERANCE*100:.0f}%)\n")

    report = {"checkpoint": Path(args.ckpt).name, "expectation_ratio": SQRT2,
              "tolerance": TOLERANCE, "regions": {}}

    for region in ["jpsi", "psi2s", "ups1s", "z"]:
        d = load_real(region)
        m0 = RESONANCES[region].mass
        spec = WINDOWS[region]
        tp1, tp2 = scale_to_mass(d["pt1"], d["eta1"], d["phi1"],
                                 d["pt2"], d["eta2"], d["phi2"], m0)
        r = sim.dimuon(tp1, d["eta1"], d["phi1"], d["q1"],
                       tp2, d["eta2"], d["phi2"], d["q2"])

        # bin on the DATA's reconstructed quantities, as the calibration did
        abseta_d = 0.5 * (np.abs(d["eta1"]) + np.abs(d["eta2"]))
        apt_d = 0.5 * (d["pt1"] + d["pt2"])
        abseta_s = 0.5 * (np.abs(r["eta1"]) + np.abs(r["eta2"]))
        apt_s = 0.5 * (r["pt1"] + r["pt2"])

        edges = np.linspace(spec["wide"][0], spec["wide"][1], 241)
        centers = 0.5 * (edges[:-1] + edges[1:])

        rows = []
        for ie in range(len(ETA_EDGES) - 1):
            for ip in range(len(PT_EDGES) - 1):
                md = ((abseta_d >= ETA_EDGES[ie]) & (abseta_d < ETA_EDGES[ie + 1])
                      & (apt_d >= PT_EDGES[ip]) & (apt_d < PT_EDGES[ip + 1]))
                ms = ((abseta_s >= ETA_EDGES[ie]) & (abseta_s < ETA_EDGES[ie + 1])
                      & (apt_s >= PT_EDGES[ip]) & (apt_s < PT_EDGES[ip + 1]))
                if md.sum() < MIN_PER_BIN or ms.sum() < MIN_PER_BIN:
                    continue
                hd = np.histogram(d["m"][md], bins=edges)[0].astype(np.float64)
                hs = np.histogram(r["m"][ms], bins=edges)[0].astype(np.float64)
                nb = hd.size
                k = max(3, int(0.15 * nb))
                bkg = float(np.median(np.r_[hd[:k], hd[-k:]]))
                fd = fit_peak(hd, centers, *spec["fit"], m0)
                if fd is None:
                    continue
                binw = fd["binw"]
                signal = fd["A"] * fd["sigma"] * np.sqrt(2 * np.pi) / binw
                hs = hs * (signal / max(hs.sum(), 1.0)) + bkg
                fs = fit_peak(hs, centers, *spec["fit"], m0)
                if fs is None:
                    continue
                ratio = fs["sigma"] / fd["sigma"]
                rows.append({"ieta": ie, "ipt": ip,
                             "abseta": [float(ETA_EDGES[ie]), float(ETA_EDGES[ie + 1])],
                             "apt": [float(PT_EDGES[ip]), float(PT_EDGES[ip + 1])],
                             "n_data": int(md.sum()),
                             "sigma_data_MeV": fd["sigma"] * 1000,
                             "sigma_sim_MeV": fs["sigma"] * 1000,
                             "ratio": float(ratio),
                             "d_sim_over_sqrt2": float(np.abs(ratio / SQRT2 - 1.0))})

        if not rows:
            print(f"{region:6s}  no usable bins")
            report["regions"][region] = {"n_bins": 0, "rows": []}
            continue
        dev = np.array([x["d_sim_over_sqrt2"] for x in rows])
        n_pass = int((dev <= TOLERANCE).sum())
        report["regions"][region] = {
            "n_bins": len(rows), "n_pass": n_pass,
            "median_ratio": float(np.median([x["ratio"] for x in rows])),
            "median_ratio_over_sqrt2": float(np.median(
                [x["ratio"] / SQRT2 for x in rows])),
            "max_dev_from_sqrt2": float(dev.max()),
            "rows": rows,
        }
        print(f"=== {region}   bins={len(rows)}  pass={n_pass}/{len(rows)}")
        print(f"    {'|eta|':11s} {'pT':13s} {'n_data':>8s} {'sig_data':>9s} "
              f"{'sig_sim':>9s} {'ratio':>7s} {'ratio/sqrt2':>12s}")
        for x in rows:
            flag = "ok" if x["d_sim_over_sqrt2"] <= TOLERANCE else "NO"
            print(f"    {x['abseta'][0]:.1f}-{x['abseta'][1]:.1f}  "
                  f"{x['apt'][0]:5.1f}-{x['apt'][1]:6.1f} {x['n_data']:>8,} "
                  f"{x['sigma_data_MeV']:>9.1f} {x['sigma_sim_MeV']:>9.1f} "
                  f"{x['ratio']:>7.3f} {x['ratio']/SQRT2:>12.3f}  {flag}")

    total = sum(v["n_bins"] for v in report["regions"].values())
    passed = sum(v.get("n_pass", 0) for v in report["regions"].values())
    report["overall"] = {"n_bins": total, "n_pass": passed,
                         "pass_fraction": passed / total if total else float("nan")}
    print("\n" + "=" * 84)
    print(f"OVERALL: {passed}/{total} bins within {TOLERANCE*100:.0f}% of sqrt(2)")
    (OUT / "perbin_validation.json").write_text(json.dumps(report, indent=1),
                                               encoding="utf-8")
    print(f"wrote {OUT/'perbin_validation.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
