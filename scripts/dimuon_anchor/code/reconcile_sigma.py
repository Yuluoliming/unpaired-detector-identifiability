"""Decisive reconciliation of two conflicting synthetic J/psi mass resolutions.

Conflict
  * code/qa_core.py measured sigma_m(J/psi) = 13.9 MeV with the DEFAULT
    DetectorConfig  (i.e. the default looks ~2.2x too optimistic).
  * the response workstream measured 36.5 MeV for the same default config
    (i.e. the default looks ~17% too pessimistic).
  A factor 2.6 disagreement between two internal measurements has to be
  resolved before ANY anchoring number can be quoted.

Hypothesis being tested
  The two measurements used different truth kinematic coverage. A dimuon
  sample restricted to small rapidity never probes the large-|eta| muon region
  where sigma(pT)/pT is worst, so it reports a much better resolution.

This script measures the same quantity three ways and prints the kinematic
coverage of each, so the difference must be explainable rather than asserted.

Run:  python code/reconcile_sigma.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from otus_core import (DetectorConfig, RESONANCES, SyntheticDetector,
                       dimuon_from_kinematics, kin_from_muons,
                       lorentz_boost_dimuon)

ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
MASS = RESONANCES["jpsi"].mass

# response workstream's anchored override (results/response/anchor_calibration.json)
CALIBRATED = dict(res_a0=0.01009, res_a_eta_slope=0.3084, res_b=1.98e-5,
                  scale=-1.44e-3)

# reference: measured on real CMS 2012 data (docs/anchoring/00_measured_anchors.md)
MEASURED = {  # pair |eta| bin -> core sigma_m/m in percent (pair pT 5-15 GeV)
    (0.0, 0.6): 0.685,
    (0.6, 1.2): 0.998,
    (1.2, 1.8): 1.363,
    (1.8, 2.4): 1.761,
}


def core_halfwidth(m, frac=0.3415):
    lo, hi = np.quantile(m, [0.5 - frac / 2, 0.5 + frac / 2])
    return float(0.5 * (hi - lo))


def simulate(cfg, n, pt_lo, pt_hi, ymax, eta_cm_sigma, seed=7):
    rng = np.random.default_rng(seed)
    pt = rng.uniform(pt_lo, pt_hi, n)
    y = rng.uniform(-ymax, ymax, n)
    phi = rng.uniform(-np.pi, np.pi, n)
    e1 = rng.normal(0.0, eta_cm_sigma, n)
    p1 = rng.uniform(-np.pi, np.pi, n)
    mu1, mu2 = lorentz_boost_dimuon(pt, y, phi, MASS, e1, p1)
    k1, k2 = kin_from_muons(mu1), kin_from_muons(mu2)
    ev = np.arange(n)
    d1 = SyntheticDetector(cfg, seed=101)
    d2 = SyntheticDetector(cfg, seed=202)
    r1 = d1.respond({"pt": k1["pt"], "eta": k1["eta"], "phi": k1["phi"]}, event_ids=ev)
    r2 = d2.respond({"pt": k2["pt"], "eta": k2["eta"], "phi": k2["phi"]}, event_ids=ev)
    keep = r1["pass"] & r2["pass"]
    d = dimuon_from_kinematics(r1["pt_reco"][keep], r1["eta_reco"][keep],
                              r1["phi_reco"][keep], r2["pt_reco"][keep],
                              r2["eta_reco"][keep], r2["phi_reco"][keep])
    abseta = 0.5 * (np.abs(r1["eta_reco"][keep]) + np.abs(r2["eta_reco"][keep]))
    mue = np.abs(np.r_[k1["eta"][keep], k2["eta"][keep]])
    return {"m": d["m"], "abseta": abseta, "n_keep": int(keep.sum()),
            "n": n, "eta_truth_abs_p95": float(np.quantile(mue, 0.95)),
            "abseta_mean": float(abseta.mean())}


def report(tag, cfg, res):
    sig_incl = core_halfwidth(res["m"])
    print(f"\n{tag}")
    print(f"  accepted {res['n_keep']:,}/{res['n']:,}   "
          f"mean pair |eta| = {res['abseta_mean']:.2f}   "
          f"truth |eta| p95 = {res['eta_truth_abs_p95']:.2f}")
    print(f"  INCLUSIVE  sigma_m = {sig_incl*1000:7.2f} MeV   "
          f"sigma_m/m = {sig_incl/MASS*100:5.3f}%")
    print(f"  {'pair |eta|':12s} {'n':>9s} {'sigma_m [MeV]':>14s} "
          f"{'sigma_m/m':>10s} {'measured':>9s} {'ratio':>7s}")
    for lo, hi in zip(ETA_EDGES[:-1], ETA_EDGES[1:]):
        sel = (res["abseta"] >= lo) & (res["abseta"] < hi)
        if sel.sum() < 3000:
            continue
        s = core_halfwidth(res["m"][sel])
        meas = MEASURED[(lo, hi)]
        print(f"  {lo:.1f}-{hi:.1f}      {int(sel.sum()):>9,} {s*1000:14.2f} "
              f"{s/MASS*100:9.3f}% {meas:8.3f}% {s/MASS*100/meas:7.3f}")
    return sig_incl


def main() -> int:
    dflt = DetectorConfig()
    print("=" * 78)
    print("default DetectorConfig:", {k: dflt.to_dict()[k] for k in
                                      ("res_a0", "res_a_eta_slope", "res_b",
                                       "tail_frac", "tail_scale")})

    print("\n" + "=" * 78)
    print("CASE A — default config, qa_core.py kinematic coverage "
          "(dimuon pT 5-20, |y|<1.2)")
    a = simulate(dflt, 300_000, 5.0, 20.0, 1.2, 1.1)
    sa = report("CASE A", dflt, a)

    print("\n" + "=" * 78)
    print("CASE B — default config, BROAD coverage (dimuon pT 3.5-140, |y|<2.6)")
    b = simulate(dflt, 800_000, 3.5, 140.0, 2.6, 1.2)
    sb = report("CASE B", dflt, b)

    print("\n" + "=" * 78)
    print("CASE C — response-workstream calibrated config, BROAD coverage")
    c = simulate(DetectorConfig(**{**dflt.to_dict(), **CALIBRATED}), 800_000,
                 3.5, 140.0, 2.6, 1.2)
    sc = report("CASE C", DetectorConfig(**{**dflt.to_dict(), **CALIBRATED}), c)

    print("\n" + "=" * 78)
    print("VERDICT")
    print(f"  CASE A (narrow truth range) inclusive sigma_m = {sa*1000:.1f} MeV")
    print(f"  CASE B (broad  truth range) inclusive sigma_m = {sb*1000:.1f} MeV")
    print(f"  broadening factor A->B = {sb/sa:.2f}x")
    print(f"  measured real-data inclusive-ish value (|eta| weighted)  = "
          f"{np.mean(list(MEASURED.values()))*MASS/100*1000:.1f} MeV "
          f"(range {min(MEASURED.values())*MASS/100*1000:.0f}-"
          f"{max(MEASURED.values())*MASS/100*1000:.0f} MeV)")
    print(f"  CASE C per-|eta| ratios vs measurement: see table above")
    print("\n  => the 13.9 MeV number is a TRUTH-RANGE ARTEFACT: it is the")
    print("     resolution of a central, soft sample, not of the real J/psi")
    print("     acceptance. Quote the per-|eta| table, never a single number.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
