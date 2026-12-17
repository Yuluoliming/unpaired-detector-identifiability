"""R4: angular properties of the rebuilt truth map.

Reuses the injection toy of code/ml/per_event_injection.py (same truth sample and
injection seed, sigma_phi = 1e-4) and reports, for 20,000 J/psi events:

  (a) per-muon and pair lab angles: rebuilt truth minus generator truth;
  (b) smeared observed minus generator truth (self-check: should be the injected
      per-muon sigma_phi / sigma_eta);
  (c) rebuilt truth minus observed (should reproduce projection_angular_bias);
  (d) direction preservation when both muon three-momenta are multiplied by one
      common scale factor;
  (e) relative pair-pT change from observed to rebuilt truth.

No paper edit here: the result is a diagnostic artifact for R4 suggestions.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.injection_chain import A0, B_SLOPE, SIGMA_ETA, SIGMA_PHI, inject, truth_from_pairs  # noqa: E402
from ml.validate_hist import load_kinematics  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402
from otus_core import RESONANCES, kin_from_muons, rebuild_at_mass_4vec, wrap_phi  # noqa: E402

M0 = RESONANCES["jpsi"].mass
N = 20000
TRUTH_SEED = 2026
INJ_SEED = 7000
SIGMA_PHI_USE = 1e-4
OUT = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/truth_map_properties.json"


def rms(x):
    x = np.asarray(x, float)
    return float(np.sqrt(np.mean(x ** 2)))


def stats(x):
    x = np.asarray(x, float)
    a = np.abs(x)
    return {"rms": rms(x), "mean": float(np.mean(x)), "max_abs": float(np.max(a)),
            "p99_abs": float(np.percentile(a, 99)), "n": int(x.size)}


def pair_obs(pt1, eta1, phi1, pt2, eta2, phi2):
    px1 = pt1 * np.cos(phi1); py1 = pt1 * np.sin(phi1); pz1 = pt1 * np.sinh(eta1)
    px2 = pt2 * np.cos(phi2); py2 = pt2 * np.sin(phi2); pz2 = pt2 * np.sinh(eta2)
    px, py, pz = px1 + px2, py1 + py2, pz1 + pz2
    pt = np.hypot(px, py)
    phi = np.arctan2(py, px)
    eta = np.arcsinh(pz / np.maximum(pt, 1e-300))
    return pt, eta, phi


def pair_dirs(pt1, eta1, phi1, pt2, eta2, phi2):
    """Unit three-vectors of the two muons and of the pair."""
    def unit(pt, eta, phi):
        p = np.stack([pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)], axis=-1)
        return p / np.linalg.norm(p, axis=-1, keepdims=True)
    u1 = unit(pt1, eta1, phi1); u2 = unit(pt2, eta2, phi2)
    pt, eta, phi = pair_obs(pt1, eta1, phi1, pt2, eta2, phi2)
    up = unit(pt, eta, phi)
    return np.stack([u1, u2], axis=1), up


def angle_between(u, v):
    d = np.clip(np.linalg.norm(u - v, axis=-1) / 2.0, 0.0, 1.0)
    return 2.0 * np.arcsin(d)


def main():
    kin = load_kinematics(M0 - 0.15, M0 + 0.15, cap=N, split="all")
    truth = truth_from_pairs(kin["pt1"], kin["eta1"], kin["phi1"],
                             kin["pt2"], kin["eta2"], kin["phi2"], M0, "cpu")
    n = min(N, truth.n)
    rng = np.random.default_rng(TRUTH_SEED)
    idx = rng.choice(truth.n, n, replace=False)
    g = {f"{c}{t}": getattr(truth, f"{c}{t}").cpu().numpy()[idx]
         for t in ("1", "2") for c in ("pt", "eta", "phi")}
    d = inject(type("T", (), {"mass": M0, "n": n,
                              "pt1": __import__("torch").as_tensor(g["pt1"]),
                              "eta1": __import__("torch").as_tensor(g["eta1"]),
                              "phi1": __import__("torch").as_tensor(g["phi1"]),
                              "pt2": __import__("torch").as_tensor(g["pt2"]),
                              "eta2": __import__("torch").as_tensor(g["eta2"]),
                              "phi2": __import__("torch").as_tensor(g["phi2"]),
                              "q": None})(),
              SIGMA_PHI_USE, np.random.default_rng(INJ_SEED))
    t1, t2 = rebuild_at_mass_4vec(d["pt1"], d["eta1"], d["phi1"],
                                  d["pt2"], d["eta2"], d["phi2"], M0)
    k1, k2 = kin_from_muons(t1), kin_from_muons(t2)

    # (a) rebuilt truth minus generator truth
    dphi_a = np.concatenate([wrap_phi(k1["phi"] - g["phi1"]),
                             wrap_phi(k2["phi"] - g["phi2"])])
    deta_a = np.concatenate([k1["eta"] - g["eta1"], k2["eta"] - g["eta2"]])
    # pair-level angles
    pt_g, eta_g, phi_g = pair_obs(g["pt1"], g["eta1"], g["phi1"],
                                  g["pt2"], g["eta2"], g["phi2"])
    pt_r, eta_r, phi_r = pair_obs(k1["pt"], k1["eta"], k1["phi"],
                                  k2["pt"], k2["eta"], k2["phi"])
    # (b) smeared observed minus generator truth
    dphi_b = np.concatenate([wrap_phi(d["phi1"] - g["phi1"]),
                             wrap_phi(d["phi2"] - g["phi2"])])
    deta_b = np.concatenate([d["eta1"] - g["eta1"], d["eta2"] - g["eta2"]])
    # (c) rebuilt truth minus observed
    dphi_c = np.concatenate([wrap_phi(k1["phi"] - d["phi1"]),
                             wrap_phi(k2["phi"] - d["phi2"])])
    deta_c = np.concatenate([k1["eta"] - d["eta1"], k2["eta"] - d["eta2"]])

    # (c2) the archived projection measurement, on the observed sample it used
    obs = load_window(M0 - 0.15, M0 + 0.15, cap=N)
    no = min(obs["m"].size, N)
    o1, o2 = rebuild_at_mass_4vec(obs["pt1"][:no], obs["eta1"][:no], obs["phi1"][:no],
                                  obs["pt2"][:no], obs["eta2"][:no], obs["phi2"][:no], M0)
    ok1, ok2 = kin_from_muons(o1), kin_from_muons(o2)
    oc1 = wrap_phi(ok1["phi"] - obs["phi1"][:no])
    oc2 = wrap_phi(ok2["phi"] - obs["phi2"][:no])
    ob1 = ok1["eta"] - obs["eta1"][:no]
    ob2 = ok2["eta"] - obs["eta2"][:no]
    c2 = {
        "n_events": int(no),
        "muon_phi": stats(np.concatenate([oc1, oc2])),
        "muon_eta": stats(np.concatenate([ob1, ob2])),
        "muon1_phi": stats(oc1), "muon1_eta": stats(ob1),
        "muon2_phi": stats(oc2), "muon2_eta": stats(ob2),
        "pair_relative_dphi": stats(wrap_phi(oc1 - oc2)),
        "pair_relative_deta": stats(ob1 - ob2),
    }

    # (d) common scale of the two three-momenta
    scale_rows = []
    for f in (0.5, 0.9, 1.1, 2.0):
        u, up = pair_dirs(k1["pt"], k1["eta"], k1["phi"],
                          k2["pt"], k2["eta"], k2["phi"])
        us, ups = pair_dirs(k1["pt"] * f, k1["eta"], k1["phi"],
                            k2["pt"] * f, k2["eta"], k2["phi"])
        scale_rows.append({
            "scale": f,
            "max_muon_angle_change_rad": float(np.max(angle_between(u, us))),
            "max_pair_angle_change_rad": float(np.max(angle_between(up, ups))),
            "angle_change_definition": "2*asin(|u-v|/2) between unit three-vectors",
        })

    # (e) pair pT change
    rel_pt = (pt_r - pt_g) / pt_g

    rep = {
        "purpose": "R4: angular properties of the rebuilt truth map, no paper edit",
        "config": {"n_events": int(n), "truth_seed": TRUTH_SEED, "inj_seed": INJ_SEED,
                   "sigma_phi_injected": SIGMA_PHI_USE, "a0": A0,
                   "b_slope": B_SLOPE, "sigma_eta": SIGMA_ETA},
        "method": ("reuse code/ml/per_event_injection.py truth sample and injection "
                   "seeds; rebuild truth at the PDG mass with rebuild_at_mass_4vec; "
                   "compare per-muon and pair lab angles; common-scale test multiplies "
                   "both muon three-momenta by one factor and measures the direction "
                   "change; pair pT change is (pT_rebuilt - pT_observed)/pT_observed"),
        "a_rebuilt_minus_generator": {
            "muon_phi": stats(dphi_a), "muon_eta": stats(deta_a),
            "pair_phi": stats(wrap_phi(phi_r - phi_g)),
            "pair_eta": stats(eta_r - eta_g),
        },
        "b_smeared_minus_generator": {
            "muon_phi": stats(dphi_b), "muon_eta": stats(deta_b),
        },
        "c_rebuilt_minus_observed": {
            "muon_phi": stats(dphi_c), "muon_eta": stats(deta_c),
        },
        "c2_archived_projection_check": c2,
        "d_common_scale": scale_rows,
        "e_pair_pt_relative_change": {
            "rms": rms(rel_pt), "max_abs": float(np.max(np.abs(rel_pt))),
            "p99_abs": float(np.percentile(np.abs(rel_pt), 99)),
            "percent_rms": rms(rel_pt) * 100,
            "n": int(rel_pt.size),
        },
        "comparison_artifact": {
            "path": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/projection_angular_bias.json",
            "note": "c should reproduce the archived per-muon phi/eta rms of the projection",
        },
    }
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("a_rebuilt_minus_generator",
                                          "b_smeared_minus_generator",
                                          "c_rebuilt_minus_observed",
                                          "d_common_scale",
                                          "e_pair_pt_relative_change")}, indent=1))


if __name__ == "__main__":
    main()
