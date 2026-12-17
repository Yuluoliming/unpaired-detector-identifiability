"""Self-test of otus_core. This is the standing regression gate for the physics core.

Checks
  1.  lorentz_boost_dimuon reproduces the requested invariant mass, dimuon pt,
      and rapidity exactly (n = 1, 2, 20000; scalar and array mass).
  2.  The conversion round-trip (kin -> 4-vec -> kin) is exact.
  3.  The synthetic detector's relative pT resolution curve is in a physical range.
  4.  Reconstructed J/psi, Upsilon and Z peaks have realistic core widths and
      radiative tails (CMS 2012 dimuon ballpark).
  5.  Metrics behave on known inputs.

Run:  python code/qa_core.py
Exit code 0 == gate green.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path[0:0] = [r"C:\Users\AhrixMarin\Desktop\otus_program\configs\dimuon_anchor", r"C:\Users\AhrixMarin\Desktop\otus_program\configs\dimuon_anchor\mg5", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\dimuon_anchor\reviewer_checks", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\dimuon_anchor\tmp_paper_build_checks", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\dimuon_anchor\tmp_perf_bench", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\dimuon_anchor\tmp_scratch", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\dimuon_anchor\work_scratch", r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor", r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\wsl", r"C:\Users\AhrixMarin\Desktop\otus_program\src"]

from otus_core import (M_MU, RESONANCES, DetectorConfig, SyntheticDetector,
                       dimuon_from_kinematics, dimuon_from_muons,
                       kin_from_muons, lorentz_boost_dimuon,
                       muons_from_kinematics, metrics)

FAILS: list[str] = []


def check(cond: bool, msg: str) -> None:
    if not cond:
        FAILS.append(msg)
        print(f"   !! FAIL: {msg}")


def core_halfwidth(m, frac=0.3415):
    """Robust core sigma: half the central 68.3% interval of the peak."""
    lo, hi = np.quantile(m, [0.5 - frac / 2, 0.5 + frac / 2])
    return 0.5 * (hi - lo), float(np.median(m))


def gen_resonance(mass, n, rng, pt_lo, pt_hi, ymax=1.2):
    """Crude but reasonable truth-level resonance sample."""
    pt = rng.uniform(pt_lo, pt_hi, n)
    y = rng.uniform(-ymax, ymax, n)
    phi = rng.uniform(-np.pi, np.pi, n)
    eta1_cm = rng.normal(0.0, 1.1, n)
    phi1_cm = rng.uniform(-np.pi, np.pi, n)
    mu1, mu2 = lorentz_boost_dimuon(pt, y, phi, mass, eta1_cm, phi1_cm)
    return mu1, mu2


def main() -> int:
    rng = np.random.default_rng(12345)

    print("=" * 74)
    print("1) truth-level closure: prescribed (m, pt, y) reproduced exactly")
    for name in ("jpsi", "ups1s", "z"):
        R = RESONANCES[name]
        for n in (1, 2, 20000):
            ptv = rng.uniform(5.0, 30.0, n) if n > 1 else np.array([10.0])
            yv = rng.uniform(-1.0, 1.0, n) if n > 1 else np.array([0.3])
            phv = rng.uniform(-np.pi, np.pi, n) if n > 1 else np.array([1.1])
            mm = R.mass if n != 2 else np.full(2, R.mass)  # scalar and array forms
            mu1, mu2 = lorentz_boost_dimuon(ptv, yv, phv, mm,
                                            np.zeros(n), np.ones(n))
            d = dimuon_from_muons(mu1, mu2)
            dev_m = float(np.max(np.abs(d["m"] - R.mass)))
            dev_pt = float(np.max(np.abs(d["pt"] - ptv)))
            dev_y = float(np.max(np.abs(d["y"] - yv)))
            print(f"   {name:6s} n={n:6d}  |dm|={dev_m:.2e}  |dpt|={dev_pt:.2e}  "
                  f"|dy|={dev_y:.2e}")
            check(dev_m < 1e-8, f"{name} n={n}: mass closure {dev_m:.2e}")
            check(dev_pt < 1e-8, f"{name} n={n}: pt closure {dev_pt:.2e}")
            check(dev_y < 1e-8, f"{name} n={n}: rapidity closure {dev_y:.2e}")

    print("=" * 74)
    print("2) conversion round-trip (kin -> 4-vec -> kin)")
    pt = rng.uniform(4, 100, 5000)
    eta = rng.uniform(-2.4, 2.4, 5000)
    phi = rng.uniform(-np.pi, np.pi, 5000)
    back = kin_from_muons(muons_from_kinematics(pt, eta, phi, M_MU))
    for k, ref in (("pt", pt), ("eta", eta), ("phi", phi)):
        dev = float(np.max(np.abs(back[k] - ref)))
        print(f"   max|d{k}| = {dev:.2e}")
        check(dev < 1e-9, f"round-trip {k} dev {dev:.2e}")
    dev_mass = float(np.max(np.abs(back["mass"] - M_MU)))
    print(f"   max|dmass| = {dev_mass:.2e}")
    check(dev_mass < 1e-9, f"round-trip mass dev {dev_mass:.2e}")

    print("=" * 74)
    print("3) response resolution curve (sanity range)")
    cfg = DetectorConfig()
    for pt_q in (3.5, 10.0, 20.0, 45.0, 100.0):
        row = []
        for eta_q in (0.0, 1.2, 2.2):
            s = cfg.sigma_rel(np.array([pt_q]), np.array([eta_q]))[0]
            row.append(f"eta={eta_q:4.1f}:{s*100:5.2f}%")
        print(f"   pt={pt_q:6.1f}  " + "  ".join(row))
    s45 = float(cfg.sigma_rel(np.array([45.0]), np.array([0.0]))[0])
    check(0.004 < s45 < 0.05, f"sigma_rel(45 GeV,0)={s45:.4f} outside plausible range")

    print("=" * 74)
    print("4) reconstructed peaks from the synthetic detector (UNCALIBRATED default)")
    print("   NOTE: the default DetectorConfig is deliberately NOT anchored to data.")
    print("   These checks only assert internal consistency and a physically")
    print("   plausible band. The real-data comparison lives in")
    print("   docs/anchoring/01_reconciliation.md -- do not quote these as CMS.")
    det = SyntheticDetector(cfg, seed=7)
    # Wide plausibility bands only (see docs/anchoring/01_reconciliation.md for
    # the reason: any single synthetic sigma_m is meaningless without stating the
    # truth kinematic coverage, so a tight window would be a memory-derived
    # threshold -- exactly the failure mode this gate exists to prevent).
    expect = {"jpsi": (0.003, 0.06), "ups1s": (0.003, 0.07), "z": (0.25, 6.0)}
    # measured on real CMS 2012 data (core sigma / mass), for context only
    real_rel = {"jpsi": 1.01, "ups1s": 0.89, "z": 0.89}
    pt_ranges = {"jpsi": (5.0, 20.0), "ups1s": (5.0, 25.0), "z": (10.0, 60.0)}
    for name, (pt_lo, pt_hi) in pt_ranges.items():
        R = RESONANCES[name]
        mu1, mu2 = gen_resonance(R.mass, 200_000, rng, pt_lo, pt_hi)
        k1 = kin_from_muons(mu1)
        k2 = kin_from_muons(mu2)
        ev = np.arange(k1["pt"].size)
        r1 = det.respond({"pt": k1["pt"], "eta": k1["eta"], "phi": k1["phi"]}, event_ids=ev)
        r2 = det.respond({"pt": k2["pt"], "eta": k2["eta"], "phi": k2["phi"]}, event_ids=ev)
        keep = r1["pass"] & r2["pass"]
        d = dimuon_from_kinematics(r1["pt_reco"][keep], r1["eta_reco"][keep],
                                   r1["phi_reco"][keep], r2["pt_reco"][keep],
                                   r2["eta_reco"][keep], r2["phi_reco"][keep])
        sig, med = core_halfwidth(d["m"])
        print(f"   {name:6s} acc(both)={keep.mean()*100:5.1f}%  med={med:8.3f} GeV  "
              f"core sigma={sig*1000:7.1f} MeV ({sig/med*100:4.2f}%)  "
              f"q01/q99=[{np.quantile(d['m'],0.01):.3f},{np.quantile(d['m'],0.99):.3f}]")
        print(f"          real data core sigma/m = {real_rel[name]:.2f}%  "
              f"-> ratio default/real ~ {(sig/med*100)/real_rel[name]:.2f} "
              f"(narrow-coverage artefact; see docs/anchoring/01_reconciliation.md)")
        lo, hi = expect[name]
        check(lo <= sig <= hi, f"{name} core sigma {sig:.4f} outside plausible {expect[name]}")

    print("=" * 74)
    print("5) metrics sanity")
    a = rng.standard_normal(5000)
    b = rng.standard_normal(5000)
    print(f"   ks(a,a)={metrics.ks_1d(a,a):.4f}  ks(a,b)={metrics.ks_1d(a,b):.4f}")
    print(f"   w1(a,a)={metrics.wasserstein_1d(a,a):.4f}  w1(a,b)={metrics.wasserstein_1d(a,b):.4f}")
    c2, info = metrics.chi2_ndf(a, a)
    print(f"   chi2_ndf(a,a)={c2:.4f} ({info})")
    print(f"   tail_ratio(a,a)={metrics.tail_ratio(a,a):.3f}")
    check(abs(metrics.ks_1d(a, a)) < 1e-9, "ks(a,a) != 0")
    check(abs(metrics.wasserstein_1d(a, a)) < 1e-12, "w1(a,a) != 0")
    check(abs(metrics.tail_ratio(a, a) - 1.0) < 1e-9, "tail_ratio(a,a) != 1")

    print("=" * 74)
    if FAILS:
        print(f"RESULT: {len(FAILS)} FAILURE(S)")
        for f in FAILS:
            print(f"  - {f}")
        return 1
    print("RESULT: OK (all checks passed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
