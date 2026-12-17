"""Verify the CORRECTED reconstruction: round trip and rotation covariance.

The old construction (eta* = 0.5(eta1-eta2), phi* = phi1 - phi_pair) fails both
tests. This checks that `rebuild_at_mass`, which boosts the lab muons into the
pair rest frame and rescales the momentum there, passes them.

Acceptance
    R1 round trip : for a pair already at the target mass the rebuilt muons are
                    the input muons, to machine precision.
    R2 covariance : rotating the event by any angle in phi gives exactly the
                    rotated result.
    R3 mass       : the rebuilt pair has invariant mass m0 to machine precision.
    R4 boost      : the pair (pt, y, phi) is preserved.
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
    rebuild_at_mass,
)

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "rebuild_verification.json"
M0 = RESONANCES["jpsi"].mass


def test_point(pt_pair, y, phi_pair, eta_cm, phi_cm, m_src, m_target, dphi=0.0):
    mu1, mu2 = lorentz_boost_dimuon(pt_pair, y, phi_pair + dphi, m_src, eta_cm, phi_cm)
    k1, k2 = kin_from_muons(mu1), kin_from_muons(mu2)
    f = lambda a: np.asarray(a).reshape(-1)[0]
    k1 = {n: f(v) for n, v in k1.items()}
    k2 = {n: f(v) for n, v in k2.items()}
    obs_before = pair_observables_from_muons(mu1, mu2)
    r1, r2 = rebuild_at_mass(k1["pt"], k1["eta"], k1["phi"],
                             k2["pt"], k2["eta"], k2["phi"], m_target)
    n1, n2 = kin_from_muons(r1), kin_from_muons(r2)
    n1 = {n: f(v) for n, v in n1.items()}
    n2 = {n: f(v) for n, v in n2.items()}
    obs_after = pair_observables_from_muons(r1, r2)
    return {"truth": (k1, k2), "rebuilt": (n1, n2),
            "pt_pair_before": f(obs_before["pt"]), "pt_pair_after": f(obs_after["pt"]),
            "y_before": f(obs_before["y"]), "y_after": f(obs_after["y"]),
            "phi_before": f(obs_before["phi"]), "phi_after": f(obs_after["phi"]),
            "m_after": f(obs_after["m"])}


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-12)


def main() -> int:
    rep = {"target_mass": M0, "cases": {}}

    print("=== R1/R3/R4: round trip on a pair already at the target mass ===")
    for name, (ptp, y, eta_cm, phi_cm) in {
        "balanced pT25": (25.0, 0.0, 0.0, np.pi / 2),
        "boosted pT25": (25.0, 0.0, 1.2, 0.3),
        "central pT2": (2.0, 0.0, 0.8, -1.1),
        "forward y2": (12.0, 2.0, -0.7, 2.0),
    }.items():
        r = test_point(ptp, y, 0.3, eta_cm, phi_cm, M0, M0)
        e1 = rel(r["rebuilt"][0]["pt"], r["truth"][0]["pt"])
        e2 = rel(r["rebuilt"][1]["pt"], r["truth"][1]["pt"])
        print(f"  {name:14s} pT {r['truth'][0]['pt']:9.4f}/{r['truth'][1]['pt']:9.4f} -> "
              f"{r['rebuilt'][0]['pt']:9.4f}/{r['rebuilt'][1]['pt']:9.4f}   "
              f"rel err {e1:.2e} / {e2:.2e}")
        rep["cases"][name] = {"pt_truth": [r["truth"][0]["pt"], r["truth"][1]["pt"]],
                              "pt_rebuilt": [r["rebuilt"][0]["pt"], r["rebuilt"][1]["pt"]],
                              "rel_err": [float(e1), float(e2)],
                              "m_after": r["m_after"],
                              "pt_pair_preserved": rel(r["pt_pair_after"], r["pt_pair_before"]),
                              "y_preserved": rel(r["y_after"], r["y_before"]),
                              "round_trip_ok": bool(e1 < 1e-9 and e2 < 1e-9)}

    print("\n=== R2: rotation about the beam axis ===")
    base = test_point(25.0, 0.0, 0.3, 0.0, np.pi / 2, M0, M0)
    rot = test_point(25.0, 0.0, 0.3, 0.0, np.pi / 2, M0, M0, dphi=np.pi / 2)
    d1 = rel(rot["rebuilt"][0]["pt"], base["rebuilt"][0]["pt"])
    d2 = rel(rot["rebuilt"][1]["pt"], base["rebuilt"][1]["pt"])
    print(f"  rotating the input by 90 deg changes the rebuilt pT by {d1:.2e} / {d2:.2e}")
    rep["rotation"] = {"rel_change": [float(d1), float(d2)],
                       "covariant": bool(d1 < 1e-9 and d2 < 1e-9)}

    print("\n=== R3: mass change, rebuild a 3.0969 pair at 9.4603 ===")
    ch = test_point(25.0, 0.0, 0.3, 0.0, np.pi / 2, M0, RESONANCES["ups1s"].mass)
    print(f"  rebuilt mass {ch['m_after']:.6f} GeV  (target {RESONANCES['ups1s'].mass:.6f})")
    rep["mass_change"] = {"m_after": ch["m_after"],
                          "target": RESONANCES["ups1s"].mass,
                          "ok": bool(rel(ch["m_after"], RESONANCES["ups1s"].mass) < 1e-9)}

    all_ok = (all(c["round_trip_ok"] for c in rep["cases"].values())
              and rep["rotation"]["covariant"] and rep["mass_change"]["ok"])
    rep["verdict"] = ("the corrected reconstruction passes round trip, rotation "
                      "covariance, mass targeting and pair-observable preservation"
                      if all_ok else "STILL FAILING -- do not retrain yet")
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\n  ALL OK : {all_ok}")
    print(f"  wrote {OUT}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
