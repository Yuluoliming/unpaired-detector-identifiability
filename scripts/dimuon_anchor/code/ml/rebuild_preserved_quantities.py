"""Quantities preserved by the rest-frame mass rebuild.

Runs rebuild_at_mass_4vec on 20,000 data pairs in the J/psi window
(|m - m_PDG| < 150 MeV) and measures, before vs after:

  * pair rapidity y, pair azimuth phi, pair velocity beta;
  * pair pT ratio against the expected scale m_PDG/m;
  * relative pair-pT change and (m_PDG/m - 1) on the same events.

No paper edit here.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.spectra_closure import load_window  # noqa: E402
from otus_core import M_MU, RESONANCES, rebuild_at_mass_4vec, wrap_phi  # noqa: E402

M0 = RESONANCES["jpsi"].mass
HALF_WINDOW = 0.15
N = 20000
OUT = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/rebuild_preserved_quantities.json"


def pair_kinematics(pt1, eta1, phi1, pt2, eta2, phi2):
    """Pair four-vector and derived quantities with the physical muon mass."""
    px1 = pt1 * np.cos(phi1); py1 = pt1 * np.sin(phi1); pz1 = pt1 * np.sinh(eta1)
    px2 = pt2 * np.cos(phi2); py2 = pt2 * np.sin(phi2); pz2 = pt2 * np.sinh(eta2)
    px, py, pz = px1 + px2, py1 + py2, pz1 + pz2
    e = (np.sqrt(px1 ** 2 + py1 ** 2 + pz1 ** 2 + M_MU ** 2)
         + np.sqrt(px2 ** 2 + py2 ** 2 + pz2 ** 2 + M_MU ** 2))
    pt = np.hypot(px, py)
    phi = np.arctan2(py, px)
    y = 0.5 * np.log((e + pz) / (e - pz))
    mass = np.sqrt(np.maximum(e ** 2 - px ** 2 - py ** 2 - pz ** 2, 0.0))
    beta = np.stack([px, py, pz], axis=-1) / e[..., None]
    return {"e": e, "px": px, "py": py, "pz": pz, "pt": pt, "phi": phi, "y": y,
            "mass": mass, "beta": beta}


def max_abs(x):
    return float(np.max(np.abs(np.asarray(x, float))))


def rms(x):
    x = np.asarray(x, float)
    return float(np.sqrt(np.mean(x ** 2)))


def main():
    kin = load_window(M0 - HALF_WINDOW, M0 + HALF_WINDOW, cap=N)
    n = min(N, kin["pt1"].size)
    cols = {k: np.asarray(kin[k], float)[:n] for k in
            ("pt1", "eta1", "phi1", "pt2", "eta2", "phi2")}

    t1, t2 = rebuild_at_mass_4vec(cols["pt1"], cols["eta1"], cols["phi1"],
                                  cols["pt2"], cols["eta2"], cols["phi2"], M0)
    # rebuild_at_mass_4vec returns four-vectors; convert back to per-muon kinematics
    def to_kin(mu):
        pt = np.hypot(mu["px"], mu["py"])
        phi = np.arctan2(mu["py"], mu["px"])
        eta = np.arcsinh(mu["pz"] / np.maximum(pt, 1e-300))
        return pt, eta, phi
    r_pt1, r_eta1, r_phi1 = to_kin(t1)
    r_pt2, r_eta2, r_phi2 = to_kin(t2)

    before = pair_kinematics(cols["pt1"], cols["eta1"], cols["phi1"],
                             cols["pt2"], cols["eta2"], cols["phi2"])
    after = pair_kinematics(r_pt1, r_eta1, r_phi1, r_pt2, r_eta2, r_phi2)

    dy = after["y"] - before["y"]
    dphi = wrap_phi(after["phi"] - before["phi"])
    dbeta_vec = after["beta"] - before["beta"]
    dbeta_mag = np.linalg.norm(dbeta_vec, axis=-1)

    scale = M0 / before["mass"]
    pt_ratio = after["pt"] / before["pt"]
    pt_rel = (after["pt"] - before["pt"]) / before["pt"]

    rep = {
        "purpose": "quantities preserved by rebuild_at_mass_4vec",
        "config": {"window_GeV": HALF_WINDOW, "m_PDG_GeV": M0, "n_events": int(n),
                   "source": "D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_v1 (J/psi window); pair mass recomputed from the stored per-muon kinematics in float64",
                   "sample": "first 20000 selected pairs in shard order"},
        "method": ("load_window(|m-m_PDG|<0.15, cap=20000); rebuild each pair at m0; "
                   "pair quantities from the summed muon four-momenta with the physical "
                   "muon mass; dbeta is the componentwise vector difference and "
                   "dbeta_mag its Euclidean norm"),
        "max_abs_change": {
            "pair_y": max_abs(dy),
            "pair_phi_rad": max_abs(dphi),
            "pair_beta_component": max_abs(dbeta_vec),
            "pair_beta_vector_magnitude": max_abs(dbeta_mag),
        },
        "pt_ratio_vs_m0_over_m": {
            "max_abs_difference": max_abs(pt_ratio - scale),
            "rms": rms(pt_ratio - scale),
        },
        "pt_relative_change": {"rms": rms(pt_rel), "percent_rms": rms(pt_rel) * 100.0,
                               "max_abs": max_abs(pt_rel)},
        "m0_over_m_minus_one": {"rms": rms(scale - 1.0),
                                "max_abs": max_abs(scale - 1.0)},
        "n_events": int(n),
    }
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()