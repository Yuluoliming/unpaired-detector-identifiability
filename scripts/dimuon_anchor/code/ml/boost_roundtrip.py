"""Is the pseudo-truth reconstruction a correct inverse boost?

The claim under test
    The truth construction takes an observed pair, keeps its (pT, y, phi), sets the
    dimuon mass to the PDG value, and rebuilds the two muons with
        eta*  = 0.5*(eta1 - eta2)
        phi*  = phi1 - phi_pair
    as the rest-frame direction, then boosts forward.

    For a pair with a TRANSVERSE boost that is not the inverse of the observed
    event: the correct rest-frame direction comes from boosting the lab muon back
    to the pair rest frame, not from the pseudorapidity difference.

The tests
    T1 round trip   : build a pair at an exact mass, run it through the
                      reconstruction, and ask whether the single-muon kinematics
                      come back. They must if the map is an inverse.
    T2 covariance   : rotating the whole event about the beam axis is a symmetry
                      of the detector in phi. Any reconstruction must return the
                      rotated single-muon kinematics. A failure here cannot be
                      blamed on a modelling choice.

Both tests use the project's own functions, and the exact case reported in the
review: pair pT = 25 GeV, both muons at 12.595 GeV, mass = m(J/psi).

Run:  python code/ml/boost_roundtrip.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from otus_core import (  # noqa: E402
    RESONANCES,
    kin_from_muons,
    lorentz_boost_dimuon,
)
from ml.fastsim import pair_observables  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "boost_roundtrip.json"
M0 = RESONANCES["jpsi"].mass


def lab_muons(pt_pair, y, phi_pair, m, eta1_cm, phi1_cm):
    """Build lab muons from pair kinematics and a rest-frame direction."""
    return lorentz_boost_dimuon(pt_pair, y, phi_pair, m, eta1_cm, phi1_cm)


def reconstruct(pt1, eta1, phi1, pt2, eta2, phi2, m0):
    """The code's reconstruction: observed kinematics -> exact-mass truth."""
    obs = pair_observables(pt1, eta1, phi1, pt2, eta2, phi2)
    eta1_cm = 0.5 * (eta1 - eta2)
    phi1_cm = phi1 - obs["phi"]
    return lab_muons(obs["pt"], obs["y"], obs["phi"], m0, eta1_cm, phi1_cm)


def main() -> int:
    # ---- the exact case from the review -------------------------------------
    pt_pair, y, phi_pair = 25.0, 0.0, 0.0
    # The balanced configuration: the decay axis perpendicular to the boost
    # direction gives both muons the same lab pT. That is eta* = 0, phi* = pi/2,
    # which is also the default phi1_cm in the production code.
    eta_cm0, phi_cm0 = 0.0, np.pi / 2.0
    mu1, mu2 = lab_muons(pt_pair, y, phi_pair, M0, eta_cm0, phi_cm0)
    k1, k2 = kin_from_muons(mu1), kin_from_muons(mu2)
    for _k in (k1, k2):
        for _n in list(_k):
            _k[_n] = float(np.asarray(_k[_n]).reshape(-1)[0])
    obs0 = pair_observables(k1["pt"], k1["eta"], k1["phi"],
                            k2["pt"], k2["eta"], k2["phi"])
    print("T0  build a J/psi at pair pT = 25 GeV with two equal-pT muons")
    print(f"    eta* used to build      : {eta_cm0:+.6f}")
    print(f"    resulting muon pT       : {k1['pt']:.4f} / {k2['pt']:.4f} GeV")
    print(f"    resulting pair mass     : {obs0['m']:.6f} GeV  (PDG {M0:.6f})")

    # ---- T1: round trip -----------------------------------------------------
    r1, r2 = reconstruct(k1["pt"], k1["eta"], k1["phi"],
                         k2["pt"], k2["eta"], k2["phi"], M0)
    n1, n2 = kin_from_muons(r1), kin_from_muons(r2)
    for _k in (n1, n2):
        for _n in list(_k):
            _k[_n] = float(np.asarray(_k[_n]).reshape(-1)[0])
    obs1 = pair_observables(n1["pt"], n1["eta"], n1["phi"],
                            n2["pt"], n2["eta"], n2["phi"])
    print("\nT1  round trip through the reconstruction")
    print(f"    muon pT after           : {n1['pt']:.4f} / {n2['pt']:.4f} GeV")
    print(f"    mass after              : {obs1['m']:.6f} GeV")
    print(f"    pT relative error       : "
          f"{abs(n1['pt']-k1['pt'])/k1['pt']*100:.2f}% / "
          f"{abs(n2['pt']-k2['pt'])/k2['pt']*100:.2f}%")

    # ---- T2: rotation about the beam axis -----------------------------------
    dphi = np.pi / 2.0
    r1r, r2r = reconstruct(k1["pt"], k1["eta"], k1["phi"] + dphi,
                           k2["pt"], k2["eta"], k2["phi"] + dphi, M0)
    m1r, m2r = kin_from_muons(r1r), kin_from_muons(r2r)
    for _k in (m1r, m2r):
        for _n in list(_k):
            _k[_n] = float(np.asarray(_k[_n]).reshape(-1)[0])
    print(f"\nT2  same event rotated by 90 deg in phi")
    print(f"    muon pT after           : {m1r['pt']:.4f} / {m2r['pt']:.4f} GeV")
    print(f"    should equal T1         : {n1['pt']:.4f} / {n2['pt']:.4f} GeV")
    cov_bad = (abs(m1r["pt"] - n1["pt"]) > 1e-3 * max(n1["pt"], 1e-9)
               or abs(m2r["pt"] - n2["pt"]) > 1e-3 * max(n2["pt"], 1e-9))
    print(f"    rotationally covariant? : {not cov_bad}")

    rt_bad = (abs(n1["pt"] - k1["pt"]) > 1e-3 * k1["pt"]
              or abs(n2["pt"] - k2["pt"]) > 1e-3 * k2["pt"])

    # ---- T3: how often does this matter in the real sample? -----------------
    print("\nT3  fraction of the real J/psi anchors where the pair has a transverse boost")
    from ml.spectra_closure import load_window
    d = load_window(M0 - 0.15, M0 + 0.15, cap=400_000)
    obs = pair_observables(d["pt1"], d["eta1"], d["phi1"],
                           d["pt2"], d["eta2"], d["phi2"])
    pt_pair = obs["pt"]
    frac = float(np.mean(pt_pair > 5.0))
    print(f"    pairs with pair pT > 5 GeV: {frac*100:.2f}%   "
          f"median pair pT = {np.median(pt_pair):.1f} GeV")

    rep = {
        "test_case": {"pair_pt_GeV": pt_pair if isinstance(pt_pair, float) else 25.0,
                      "eta_star_used": float(eta_cm0), "phi_star_used": float(phi_cm0),
                      "truth_muon_pt": [float(k1["pt"]), float(k2["pt"])],
                      "reconstructed_muon_pt": [float(n1["pt"]), float(n2["pt"])],
                      "rotated_muon_pt": [float(m1r["pt"]), float(m2r["pt"])],
                      "mass_before": float(obs0["m"]), "mass_after": float(obs1["m"])},
        "round_trip_fails": bool(rt_bad),
        "rotation_covariance_fails": bool(cov_bad),
        "consequence": ("if either flag is true, the pseudo-truth single-muon "
                        "kinematics are not the observed ones, and every closure "
                        "number built on this construction must be re-derived"),
        "fraction_of_Jpsi_pairs_with_transverse_boost": frac,
    }
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\n  round trip fails : {rt_bad}")
    print(f"  rotation fails   : {cov_bad}")
    print(f"  wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
