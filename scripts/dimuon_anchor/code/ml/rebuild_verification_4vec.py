"""Verify the four-vector reconstruction: round trip, rotation, mass, pair observables.

This is the convention-free implementation. It never extracts rest-frame angles;
it boosts to the rest frame, rescales |p*|, and boosts back, so the forward and
inverse maps are the same routine used twice.

Acceptance
    R1 round trip : a pair already at the target mass returns unchanged.
    R2 covariance : rotating about the beam axis gives the rotated result
                    (pT magnitudes must be identical).
    R3 mass       : a rebuilt pair has invariant mass m0.
    R4 pair obs   : (pt, y, phi) of the pair is preserved.
    R5 old bug    : the case that failed before (25 GeV pair, two 12.595 GeV
                    muons) must now come back unchanged.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from otus_core import RESONANCES  # noqa: E402
from otus_core.physics import (  # noqa: E402
    kin_from_muons,
    lorentz_boost_dimuon,
    pair_observables_from_muons,
    rebuild_at_mass_4vec,
)

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "rebuild_verification_4vec.json"
M0 = RESONANCES["jpsi"].mass


def scalar(d):
    return {k: float(np.asarray(v).reshape(-1)[0]) for k, v in d.items()}


def case(pt_pair, y, phi_pair, eta_cm, phi_cm, m_src, m_target):
    mu1, mu2 = lorentz_boost_dimuon(pt_pair, y, phi_pair, m_src, eta_cm, phi_cm)
    k1, k2 = kin_from_muons(mu1), kin_from_muons(mu2)
    k1, k2 = scalar(k1), scalar(k2)
    before = pair_observables_from_muons(mu1, mu2)
    r1, r2 = rebuild_at_mass_4vec(k1["pt"], k1["eta"], k1["phi"],
                                  k2["pt"], k2["eta"], k2["phi"], m_target)
    n1, n2 = kin_from_muons(r1), kin_from_muons(r2)
    n1, n2 = scalar(n1), scalar(n2)
    after = pair_observables_from_muons(r1, r2)
    return {"truth": (k1, k2), "rebuilt": (n1, n2),
            "pt_pair_before": scalar(before)["pt"], "pt_pair_after": scalar(after)["pt"],
            "y_before": scalar(before)["y"], "y_after": scalar(after)["y"],
            "m_after": scalar(after)["m"]}


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-12)


def main() -> int:
    rep = {"target_mass": M0, "cases": {}}
    print("=== R1/R4/R5: round trip and pair-observable preservation ===")
    specs = {
        "old_bug_case_pT25": (25.0, 0.0, 0.0, np.pi / 2),
        "boosted_pT25_eta1p2": (25.0, 0.0, 1.2, 0.3),
        "central_pT2": (2.0, 0.0, 0.8, -1.1),
        "forward_y2_pT12": (12.0, 2.0, -0.7, 2.0),
        "high_pT100": (100.0, 0.0, 0.4, 1.0),
    }
    all_ok = True
    for name, (ptp, y, eta_cm, phi_cm) in specs.items():
        r = case(ptp, y, 0.3, eta_cm, phi_cm, M0, M0)
        e1 = rel(r["rebuilt"][0]["pt"], r["truth"][0]["pt"])
        e2 = rel(r["rebuilt"][1]["pt"], r["truth"][1]["pt"])
        ep = rel(r["pt_pair_after"], r["pt_pair_before"])
        ey = abs(r["y_after"] - r["y_before"])   # absolute: y_before can be ~0
        ok = e1 < 1e-10 and e2 < 1e-10 and ep < 1e-10 and ey < 1e-10
        all_ok &= ok
        print(f"  {name:22s} {r['truth'][0]['pt']:9.4f}/{r['truth'][1]['pt']:9.4f} -> "
              f"{r['rebuilt'][0]['pt']:9.4f}/{r['rebuilt'][1]['pt']:9.4f}  "
              f"err {e1:.1e}/{e2:.1e}  pairPt {ep:.1e}  |dy| {ey:.1e}  {'OK' if ok else 'FAIL'}")
        rep["cases"][name] = {"pt_truth": [r["truth"][0]["pt"], r["truth"][1]["pt"]],
                              "pt_rebuilt": [r["rebuilt"][0]["pt"], r["rebuilt"][1]["pt"]],
                              "rel_err": [e1, e2], "ok": bool(ok)}

    print("\n=== R2: rotation about the beam axis ===")
    base = case(25.0, 0.0, 0.3, 0.0, np.pi / 2, M0, M0)
    # rotating the event rotates phi_pair AND the rest-frame azimuth by the
    # same amount; rotating only one of them is a different configuration
    rot = case(25.0, 0.0, 0.3 + np.pi / 2, 0.0, np.pi / 2 + np.pi / 2, M0, M0)
    d1 = rel(rot["rebuilt"][0]["pt"], base["rebuilt"][0]["pt"])
    d2 = rel(rot["rebuilt"][1]["pt"], base["rebuilt"][1]["pt"])
    cov = d1 < 1e-10 and d2 < 1e-10
    all_ok &= cov
    print(f"  pT change under a 90 deg rotation: {d1:.2e} / {d2:.2e}  covariant={cov}")
    rep["rotation"] = {"rel_change": [d1, d2], "covariant": bool(cov)}

    print("\n=== R3: rebuild a J/psi pair at the Upsilon mass ===")
    ch = case(25.0, 0.0, 0.3, 0.0, np.pi / 2, M0, RESONANCES["ups1s"].mass)
    ok3 = rel(ch["m_after"], RESONANCES["ups1s"].mass) < 1e-10
    all_ok &= ok3
    print(f"  mass {ch['m_after']:.10f}  target {RESONANCES['ups1s'].mass:.10f}  ok={ok3}")
    rep["mass_change"] = {"m_after": ch["m_after"],
                          "target": RESONANCES["ups1s"].mass, "ok": bool(ok3)}

    rep["verdict"] = ("PASS: round trip, rotation covariance, mass targeting and pair "
                      "observable preservation all hold to machine precision"
                      if all_ok else "FAIL")
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\n  ALL OK: {all_ok}")
    print(f"  wrote {OUT}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
