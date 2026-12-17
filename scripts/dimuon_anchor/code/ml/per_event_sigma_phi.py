
"""Can a per-event fit tighten sigma_phi on the existing sample?

Two channels exist:
  (a) angular residuals c = phi_obs - phi_truth. With an independent truth these
      measure sigma_phi directly, with statistical precision ~sigma_phi/sqrt(2N)
      (about 5e-7 rad for 20k events) -- far better than the cell-width fit.
  (b) the mass line shape. The relative-azimuth term changes the mass width by
      only ~0.4% of the added variance at nominal values, so 20k events give a
      precision comparable to the prior, not better.

On this data set there is no independent truth: the truth is rebuilt from the
same observed pair at the PDG mass. That rebuild preserves rest-frame directions
but shifts lab eta/phi by rms 1e-5 / 0.012 mrad (max 0.44 / 0.94 mrad). The
angular channel is therefore contaminated by the projection at the 3-12% level
in rms, with heavier tails. A per-event fit can tighten sigma_phi only after this
projection is calibrated (full-chain injection), not on the raw rebuilt truth.

Run: python code/ml/per_event_sigma_phi.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))
from ml.spectra_closure import load_window
from otus_core import RESONANCES, kin_from_muons, rebuild_at_mass_4vec, wrap_phi

M0 = RESONANCES["jpsi"].mass
N = 20000
SIG_A, SIG_B, SIG_C = 0.0090, 3.0e-4, 1.0e-4

def fit_sigma(x):
    """Gaussian ML scale and its 1-sigma uncertainty."""
    x = np.asarray(x, float)
    s = np.sqrt(np.mean(x**2))
    return float(s), float(s/np.sqrt(2*x.size))

def main():
    d = load_window(M0 - 0.15, M0 + 0.15, cap=N)
    n = min(d["m"].size, N)
    t1, t2 = rebuild_at_mass_4vec(d["pt1"][:n], d["eta1"][:n], d["phi1"][:n],
                                    d["pt2"][:n], d["eta2"][:n], d["phi2"][:n], M0)
    k1, k2 = kin_from_muons(t1), kin_from_muons(t2)
    # projection residuals: rebuilt truth vs observed lab angles
    b_proj = k1["eta"] - d["eta1"][:n]
    c_proj = wrap_phi(k1["phi"] - d["phi1"][:n])
    # synthetic per-event detector response on top of the truth
    rng = np.random.default_rng(5)
    c_det = SIG_C * rng.standard_normal(n)
    b_det = SIG_B * rng.standard_normal(n)
    # (a) angular channel with an independent truth: fit sigma_phi from c_det
    s_det, e_det = fit_sigma(c_det)
    # (b) the same fit on the rebuilt-truth residual (projection included)
    s_proj, e_proj = fit_sigma(c_proj)
    # (c) mass-width channel: sigma_phi changes the added variance by f
    f = 0.0036  # c-only fraction of added variance, angular_mass_scale.json
    s_mass = SIG_C/(np.sqrt(2*n)*f)
    rep = {
        "n_events": int(n),
        "projection_angular_residual": {
            "eta_rms": float(np.sqrt(np.mean(b_proj**2))),
            "eta_max": float(np.max(np.abs(b_proj))),
            "phi_rms_mrad": float(1000*np.sqrt(np.mean(c_proj**2))),
            "phi_max_mrad": float(1000*np.max(np.abs(c_proj))),
        },
        "per_event_angular_fit": {
            "synthetic_detector_sigma_phi": s_det,
            "synthetic_uncertainty": e_det,
            "rebuilt_truth_sigma_phi": s_proj,
            "rebuilt_truth_uncertainty": e_proj,
            "projection_bias_over_sigma": s_proj/SIG_C,
        },
        "mass_width_channel_precision_on_sigma_phi": float(s_mass),
        "prior_width_sigma_phi": SIG_C,
        "comment": ("the angular residual channel has the statistical power to tighten "
                    "sigma_phi by two orders of magnitude, but only with an independent "
                    "truth. On the rebuilt truth the projection bias is "
                    f"{100*s_proj/SIG_C:.1f}% of sigma_phi with heavy tails, so a per-event "
                    "fit on this sample measures the projection, not the detector. "
                    "Full-chain injection is the calibration path."),
        "existing_per_event_posterior": None,
    }
    post = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results")/"ml"/"per_event_posterior.json"
    if post.exists():
        rep["existing_per_event_posterior"] = json.loads(post.read_text()).get("per_muon")
    path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results")/"ml"/"per_event_sigma_phi.json"
    path.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))
    print("wrote", path)

if __name__ == "__main__":
    main()
