"""Translate the Lead's REAL-DATA resonance anchors into a DetectorConfig override.

WHY THIS FILE EXISTS
--------------------
The upstream DetectorConfig defaults are not the anchored response (lead measured
real resolution anchors on 74,624,201 OS dimuon pairs).  We therefore do NOT
change ``otus_core``; instead we calibrate a *covering override* of the detector
parameters so that the synthetic detector reproduces the measured peak widths.

Anchors used (lead, real CMS Run2012 open data, Gaussian-core + linear/quadratic
background fits):
  J/psi  sigma_m = 31.2 MeV (1.01%); per pair |eta|: 21-27, 31-34, 41-46, 54-58 MeV
         for pair pT 5-15 GeV.  Peak shift vs PDG: -0.129%
  psi(2S) sigma_m = 35.6 MeV; Upsilon(1S) sigma_m = 84.4 MeV; Z Gaussian sigma = 807 MeV
  Peak shifts: J/psi -0.129%, psi(2S) -0.129%, Upsilon -0.141%, Z -0.417% (FSR-suspect)

Method
------
We emulate the anchor measurement on the *synthetic* detector: exact resonance
decay truth (physics.lorentz_boost_dimuon), apply response, apply the real-ish
reco selection (both muons pt>3.5, |eta|<2.4), then per pair |eta| / pair pT bin
fit the Gaussian-core width (tail-corrected quantile estimate).  We then fit
(res_a0, res_a_eta_slope, res_b) by least squares to the anchor table, and the
overall momentum scale to the measured peak shifts.

CAVEAT (written into the output json): a core-width quantile estimator is used,
corrected analytically for the known Gaussian-core + inflated-tail mixture; it
is not a full Voigt+background fit.  This is an *anchor-driven override* of a
synthetic family, not a measurement of the real detector.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import optimize, stats

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from otus_core.detector import DetectorConfig
from otus_core.physics import RESONANCES
from response.data import (core_sigma, reco_dimuon_mass, respond_pairs,
                           sample_resonance_pairs)

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "response"

# Lead-measured anchors (real data).  Ranges -> midpoints, documented as such.
ANCHORS = {
    "jpsi": dict(mass=RESONANCES["jpsi"].mass, inclusive=31.2,
                 eta_bins=[(0.0, 0.6, 24.0), (0.6, 1.2, 32.5),
                           (1.2, 1.8, 43.5), (1.8, 2.4, 56.0)],
                 rel_shift=-0.00129, pt=(-1.0, 30.0), n=400_000),
    "psi2s": dict(mass=RESONANCES["psi2s"].mass, inclusive=35.6,
                  eta_bins=[], rel_shift=-0.00129, pt=(-1.0, 30.0), n=200_000),
    "ups1s": dict(mass=RESONANCES["ups1s"].mass, inclusive=84.4,
                  eta_bins=[], rel_shift=-0.00141, pt=(-1.0, 40.0), n=200_000),
    "z": dict(mass=RESONANCES["z"].mass, inclusive=807.0,
              eta_bins=[], rel_shift=-0.00417, pt=(-1.0, 40.0), n=200_000),
}
APT_WINDOW = (5.0, 15.0)   # pair pT window of the J/psi per-eta anchors
ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.4])


def _core_correction(frac: float, k: float) -> float:
    """half-width(16-84 quantile) of Gaussian-core + inflated-tail mixture, in
    units of the core sigma => measured_halfwidth / z = sigma_core."""
    f = float(frac)
    if f <= 0.0 or k <= 1.0:
        return 1.0

    def g(z):
        return (1 - f) * stats.norm.cdf(-z) + f * stats.norm.cdf(-z / k) - 0.1587

    z = optimize.brentq(g, 0.2, 12.0)
    return 1.0 / z


def _truth_cache(name: str, n: int) -> dict:
    rng = np.random.default_rng(1234 + sum(ord(ch) for ch in name))
    lo, hi = ANCHORS[name]["pt"]
    return sample_resonance_pairs(name, n, rng, pt_lo=max(lo, 0.5), pt_hi=hi)


def measure(cfg: DetectorConfig, name: str, truth: dict, seed: int) -> dict:
    """Synthetic emulation of the anchor measurement for one resonance."""
    reco = respond_pairs(cfg, truth, seed)
    m_rec = reco_dimuon_mass(reco, "_reco")
    m_truth = truth["m_truth"]
    dm = (m_rec - m_truth) / m_truth
    abs_eta = 0.5 * (np.abs(reco["eta1_reco"]) + np.abs(reco["eta2_reco"]))
    apt = 0.5 * (reco["pt1_reco"] + reco["pt2_reco"])
    sel = (reco["pass1"] & reco["pass2"]
           & (np.abs(reco["eta1_reco"]) < 2.4) & (np.abs(reco["eta2_reco"]) < 2.4)
           & (reco["pt1_reco"] > 3.5) & (reco["pt2_reco"] > 3.5))
    corr = _core_correction(cfg.tail_frac, cfg.tail_scale)
    out = {"n_total": int(dm.size), "n_selected": int(sel.sum()),
           "mean_shift": float(np.mean(dm[sel])) if sel.any() else float("nan"),
           "eta_slices": [], "sigma_inclusive": float("nan")}
    if sel.sum() < 200:
        return out
    d = dm[sel]
    out["sigma_inclusive"] = float(core_sigma(d) * corr)
    out["sigma_inclusive_mev"] = out["sigma_inclusive"] * m_truth[0] * 1000.0
    for lo, hi, _ in ANCHORS[name]["eta_bins"]:
        m = sel & (abs_eta >= lo) & (abs_eta < hi)
        if "jpsi" == name:
            m &= (apt >= APT_WINDOW[0]) & (apt < APT_WINDOW[1])
        if m.sum() < 1000:
            out["eta_slices"].append({"eta": [lo, hi], "n": int(m.sum()),
                                      "sigma_mev": float("nan")})
            continue
        s = float(core_sigma(dm[m]) * corr * m_truth[0] * 1000.0)
        out["eta_slices"].append({"eta": [lo, hi], "n": int(m.sum()), "sigma_mev": s,
                                  "mean_eta": float(np.mean(abs_eta[m])),
                                  "mean_mu_pt": float(np.mean(apt[m]))})
    out["mean_abs_eta"] = float(np.mean(abs_eta[sel]))
    out["mean_mu_pt"] = float(np.mean(apt[sel]))
    return out


def _jpsi_residuals(params, truths: dict) -> np.ndarray:
    a0, slope, b = float(params[0]), float(params[1]), float(params[2])
    cfg = DetectorConfig().replaced(res_a0=a0, res_a_eta_slope=slope, res_b=b)
    meas = measure(cfg, "jpsi", truths["jpsi"], seed=77)
    res = []
    for got, (_, _, target) in zip(meas["eta_slices"], ANCHORS["jpsi"]["eta_bins"]):
        s = got["sigma_mev"]
        res.append((s - target) / target if np.isfinite(s) else 1.0)
    zmeas = measure(cfg, "z", truths["z"], seed=78)["sigma_inclusive_mev"]
    res.append((zmeas - ANCHORS["z"]["inclusive"]) / ANCHORS["z"]["inclusive"])
    return np.asarray(res, dtype=np.float64)


def main() -> int:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    corr = _core_correction(DetectorConfig().tail_frac, DetectorConfig().tail_scale)
    print(f"tail-core quantile correction factor = {corr:.4f}")

    truths = {k: _truth_cache(k, v["n"]) for k, v in ANCHORS.items()}
    base = DetectorConfig()
    measured_default = {}
    for name, spec in ANCHORS.items():
        r = measure(base, name, truths[name], seed=99)
        measured_default[name] = r
        print(f"[default cfg] {name:6s} sigma_m = {r['sigma_inclusive_mev']:8.2f} MeV "
              f"(anchor {spec['inclusive']:.1f}); mean_shift={r['mean_shift']*100:+.3f}% "
              f"(anchor {spec['rel_shift']*100:+.3f}%)")
        for s in r["eta_slices"]:
            print(f"    |eta| {s['eta'][0]:.1f}-{s['eta'][1]:.1f}: "
                  f"sigma = {s['sigma_mev']:7.2f} MeV")

    # ---- fit resolution parameters to the anchor table -------------------- #
    p0 = np.array([base.res_a0, base.res_a_eta_slope, base.res_b])
    sol = optimize.least_squares(
        _jpsi_residuals, p0, args=(truths,),
        bounds=([0.004, 0.0, 1e-5], [0.040, 1.5, 8e-4]),
        x_scale=[0.01, 0.2, 1e-4], xtol=1e-10, ftol=1e-10, max_nfev=40)
    a0, slope, b = (float(v) for v in sol.x)
    cfg_fit = base.replaced(res_a0=a0, res_a_eta_slope=slope, res_b=b)
    print(f"\nfitted resolution override: a0={a0:.6g} slope={slope:.6g} res_b={b:.6g}")
    print(f"  residual vector (rel) = {np.round(sol.fun, 4)}  cost={sol.cost:.3e}")

    # overall momentum scale from the peak shifts (FSR-suspect Z excluded)
    shifts = [ANCHORS[k]["rel_shift"] for k in ("jpsi", "psi2s", "ups1s")]
    target_shift = float(np.mean(shifts))
    m0 = measure(cfg_fit, "jpsi", truths["jpsi"], seed=101)["mean_shift"]
    scale = target_shift - m0
    cfg_fin = cfg_fit.replaced(scale=scale)
    print(f"fitted momentum scale = {scale*100:+.4f}%  (target peak shift "
          f"{target_shift*100:+.4f}%)")

    # ---- full comparison table ------------------------------------------- #
    table = {}
    for name, spec in ANCHORS.items():
        r = measure(cfg_fin, name, truths[name], seed=202)
        table[name] = r
        print(f"\n[anchored override] {name:6s} sigma_m = {r['sigma_inclusive_mev']:8.2f} MeV "
              f"(anchor {spec['inclusive']:.1f}, ratio "
              f"{r['sigma_inclusive_mev']/spec['inclusive']:.3f})  "
              f"peak shift={r['mean_shift']*100:+.3f}% (anchor {spec['rel_shift']*100:+.3f}%)")
        for s in r["eta_slices"]:
            print(f"    |eta| {s['eta'][0]:.1f}-{s['eta'][1]:.1f}: "
                  f"sigma = {s['sigma_mev']:7.2f} MeV  "
                  f"(anchor {[t for lo,hi,t in ANCHORS['jpsi']['eta_bins']][:0] or ''})")
        jt = ANCHORS["jpsi"]["eta_bins"]
        for s, (lo, hi, tgt) in zip(r["eta_slices"], jt):
            s["anchor_mev"] = tgt
            s["ratio"] = s["sigma_mev"] / tgt if np.isfinite(s["sigma_mev"]) else float("nan")

    zr = table["z"]["sigma_inclusive_mev"] / ANCHORS["z"]["inclusive"]
    jr = [s["ratio"] for s in table["jpsi"]["eta_slices"]]
    payload = {
        "provenance": {
            "anchors": "lead measurement on real CMS Run2012 open data (74,624,201 OS dimuon pairs)",
            "caveats": [
                "synthetic-detector override, not a real detector measurement",
                "core width estimated by tail-corrected 16-84 quantile, not Voigt+background fit",
                "pair pT 5-15 GeV slice for J/psi per-eta anchors",
                "Z anchor not used for momentum scale (FSR-suspect)",
                "DetectorConfig defaults in otus_core are NOT modified; this is an override dict",
            ],
        },
        "override": cfg_fin.to_dict(),
        "default_config": base.to_dict(),
        "measured_default": measured_default,
        "measured_anchored": table,
        "fit": {"res_a0": a0, "res_a_eta_slope": slope, "res_b": b, "scale": scale,
                "cost": float(sol.cost), "residual_rel": sol.fun.tolist()},
        "summary": {"jpsi_ratio_per_eta": jr, "z_ratio": float(zr),
                    "jpsi_inclusive_ratio": table["jpsi"]["sigma_inclusive_mev"] / ANCHORS["jpsi"]["inclusive"],
                    "psi2s_ratio": table["psi2s"]["sigma_inclusive_mev"] / ANCHORS["psi2s"]["inclusive"],
                    "ups1s_ratio": table["ups1s"]["sigma_inclusive_mev"] / ANCHORS["ups1s"]["inclusive"]},
        "wall_s": time.time() - t0,
    }
    (OUT / "anchor_calibration.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT/'anchor_calibration.json'}  wall={time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
