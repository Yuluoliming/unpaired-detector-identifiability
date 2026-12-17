
"""How much of the dimuon mass width can the angular response move?

The paper says a relative azimuthal smearing enters the mass only at second
order in the opening angle. That phrasing is wrong: m^2 ~ p1 p2 (deta^2+dphi^2),
so a relative dphi enters m at first order in dphi, with a coefficient
proportional to dphi. What is true is that the effect is small, because
sigma_phi=1e-4 is tiny compared with the opening angle (~0.24 rad).

This script measures the variance each response mode contributes at the nominal
values, using common random numbers so the comparison is not polluted by
Monte Carlo noise.

Modes (per muon):
  common_phi : +eps on both phi (a rigid rotation)
  rel_phi    : +eps on phi1, -eps on phi2
  common_eta : +eps on both eta
  rel_eta    : +eps on eta1, -eps on eta2
  pT_scale   : independent a_i ~ N(0, sqrt(a0^2+(b*pT)^2))
  b_only     : independent b_i ~ N(0, sigma_eta)
  c_only     : independent c_i ~ N(0, sigma_phi)
  full       : all three

Output: results/ml/angular_mass_scale.json
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))
from otus_core import RESONANCES, kin_from_muons, rebuild_at_mass_4vec
from ml.fastsim import pair_observables

M0 = RESONANCES["jpsi"].mass
N = 200_000
A0, B_SLOPE = 0.0090, 3.3e-4
SIG_B, SIG_C = 3.0e-4, 1.0e-4
EPS = {"phi": 1e-4, "eta": 3e-4, "scale": 1e-3}

def load_truth():
    from ml.validate_hist import load_kinematics
    d = load_kinematics(2.55, 3.60, cap=N, split="all")
    idx = np.random.default_rng(0).choice(d["pt1"].size, size=min(N, d["pt1"].size), replace=False)
    mu1, mu2 = rebuild_at_mass_4vec(d["pt1"][idx], d["eta1"][idx], d["phi1"][idx],
                                    d["pt2"][idx], d["eta2"][idx], d["phi2"][idx], M0)
    return kin_from_muons(mu1), kin_from_muons(mu2)

def mass(k1, k2):
    return pair_observables(k1["pt"], k1["eta"], k1["phi"], k2["pt"], k2["eta"], k2["phi"])["m"]

def perturb(k1, k2, mode, eps):
    k1 = {key: np.array(val, copy=True) for key, val in k1.items()}
    k2 = {key: np.array(val, copy=True) for key, val in k2.items()}
    if mode == "common_phi":
        k1["phi"] += eps; k2["phi"] += eps
    elif mode == "rel_phi":
        k1["phi"] += eps; k2["phi"] -= eps
    elif mode == "common_eta":
        k1["eta"] += eps; k2["eta"] += eps
    elif mode == "rel_eta":
        k1["eta"] += eps; k2["eta"] -= eps
    elif mode == "scale_both":
        k1["pt"] *= (1 + eps); k2["pt"] *= (1 + eps)
    elif mode == "scale_one":
        k1["pt"] *= (1 + eps)
    else:
        raise ValueError(mode)
    return k1, k2

def apply_response(k1, k2, a1, a2, b1, b2, c1, c2):
    p1 = {"pt": k1["pt"]*(1+a1), "eta": k1["eta"]+b1, "phi": k1["phi"]+c1}
    p2 = {"pt": k2["pt"]*(1+a2), "eta": k2["eta"]+b2, "phi": k2["phi"]+c2}
    return p1, p2

def main():
    k1, k2 = load_truth()
    base = mass(k1, k2)
    n = base.size
    print(f"truth pairs {n:,}, mass rms {base.std():.3e} GeV")
    out = {"m0": M0, "n": int(n), "modes": {}}
    for mode in ("common_phi", "rel_phi", "common_eta", "rel_eta", "scale_both", "scale_one"):
        eps = EPS["phi"] if "phi" in mode else (EPS["eta"] if "eta" in mode else EPS["scale"])
        p1, p2 = perturb(k1, k2, mode, eps)
        dm = mass(p1, p2) / base - 1.0
        rms = float(np.sqrt(np.mean(dm ** 2)))
        out["modes"][mode] = {"eps": eps, "rms_dm_over_m": rms,
                              "sensitivity_per_rad_or_unit": rms / eps,
                              "max_abs_dm_over_m": float(np.max(np.abs(dm)))}
        print(f"{mode:12s} eps={eps:.1e}  rms(dm/m)={rms:.3e}  max={np.max(np.abs(dm)):.3e}")

    rng = np.random.default_rng(7)
    z = [rng.standard_normal(n) for _ in range(6)]
    sig_a = np.sqrt(A0**2 + (B_SLOPE*k1["pt"])**2)
    sig_a2 = np.sqrt(A0**2 + (B_SLOPE*k2["pt"])**2)
    draws = {
        "pT_scale": (sig_a*z[0], sig_a2*z[1], 0, 0, 0, 0),
        "b_only":   (0, 0, SIG_B*z[2], SIG_B*z[3], 0, 0),
        "c_only":   (0, 0, 0, 0, SIG_C*z[4], SIG_C*z[5]),
        "full":     (sig_a*z[0], sig_a2*z[1], SIG_B*z[2], SIG_B*z[3], SIG_C*z[4], SIG_C*z[5]),
    }
    base_var = float(base.var())
    widths = {}
    for name, (a1,a2,b1,b2,c1,c2) in draws.items():
        p1, p2 = apply_response(k1, k2, a1, a2, b1, b2, c1, c2)
        mm = mass(p1, p2)
        widths[name] = {"rms_MeV": 1000*float(mm.std()),
                        "robust_MeV": 1000*1.4826*float(np.median(np.abs(mm-np.median(mm)))),
                        "added_variance_GeV2": float(mm.var()-base_var)}
    full_var = widths["full"]["added_variance_GeV2"]
    for name in ("pT_scale", "b_only", "c_only"):
        widths[name]["variance_fraction_of_full_addition"] = widths[name]["added_variance_GeV2"]/full_var
    # absolute linear contribution of c at nominal, for reference
    rms_rel_c = out["modes"]["rel_phi"]["rms_dm_over_m"]
    abs_c_MeV = 1000*M0*rms_rel_c
    full_rms_rel = widths["full"]["rms_MeV"]/(1000*M0)
    out["monte_carlo"] = widths
    out["absolute_linear_c_MeV"] = abs_c_MeV
    out["variance_fraction_c_linear"] = (abs_c_MeV/(1000*M0*full_rms_rel))**2
    out["total"] = {"base_rms_MeV": 1000*float(base.std()),
                    "full_rms_MeV": widths["full"]["rms_MeV"],
                    "full_robust_MeV": widths["full"]["robust_MeV"]}
    out["interpretation"] = (
        "common rotation and common eta shift are exact nulls. A relative azimuth "
        "enters the mass at first order in delta_phi, with coefficient proportional "
        "to the pair opening angle; at sigma_phi=1e-4 the c-only mass width is "
        f"{widths['c_only']['rms_MeV']:.2f} MeV, about "
        f"{100*widths['c_only']['variance_fraction_of_full_addition']:.2f}% of the "
        "added variance. The effect is small because sigma_phi is small, not because "
        "the dependence is second order.")
    path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results")/"ml"/"angular_mass_scale.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("monte_carlo","absolute_linear_c_MeV","variance_fraction_c_linear","total","interpretation")}, indent=1))
    print("wrote", path)

if __name__ == "__main__":
    main()
