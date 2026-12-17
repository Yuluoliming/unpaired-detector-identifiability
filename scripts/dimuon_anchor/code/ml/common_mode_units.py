"""Common-mode units: variance fraction rho versus relative width amplitude.

The budget line "0.41% of the mass-combination variance" and the bound
"sigma_cm < 0.64%" are not the same quantity: a variance fraction rho has a
width amplitude sqrt(rho). This script measures the width increase for the
delivered v26 response at the three values that have been conflated:

    rho = 4.1e-5   -> 0.64% amplitude (the quoted bound)
    rho = 4.1e-4   -> 2.0% amplitude
    rho = 4.1e-3   -> 6.4% amplitude (what "0.41% variance" would mean)

It uses the same common-mode blending as code/ml/common_mode.py: the two muons
share a fraction rho of their pT residual while the marginal variance is held
fixed.

Run: python code/ml/common_mode_units.py
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))
from otus_core import RESONANCES, kin_from_muons, lorentz_boost_dimuon  # noqa: E402
from ml.encoder_pair import dimuon_mass  # noqa: E402
from ml.fastsim import FastSimulator, pair_observables  # noqa: E402
from ml.encoder_kinfit import load_kin  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "common_mode_units.json"
HISTS = Path(r"D:\otus_program_data\dimuon_anchor\hists") / "anchor_mass_hists.npz"
SUMMARY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json"
CKPT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v26_meanlim.pt"
RHOS = (0.0, 4.1e-5, 4.1e-4, 4.1e-3)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def core_sd(x):
    return float(0.5 * (np.percentile(x, 84) - np.percentile(x, 16)))


def main() -> int:
    sim = FastSimulator(str(CKPT), device="cpu", seed=2024)
    anc = json.loads(SUMMARY.read_text(encoding="utf-8"))
    region = "jpsi"
    m0 = RESONANCES[region].mass
    anchor = anc["regions"][region]["inclusive"]["fit"]["sigma"]
    e = np.load(HISTS)[f"m_edges_{region}"]
    kin = load_kin(float(e[0]), float(e[-1]), cap=200_000)
    rng = np.random.default_rng(6)
    n = min(80_000, kin["pt1"].size)
    t = rng.choice(kin["pt1"].size, n, replace=False)
    sel = {k: v[t] for k, v in kin.items()
           if k in ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2")}
    obs = pair_observables(sel["pt1"], sel["eta1"], sel["phi1"],
                           sel["pt2"], sel["eta2"], sel["phi2"])
    e1cm = 0.5 * (sel["eta1"] - sel["eta2"])
    f1cm = wrap(sel["phi1"] - obs["phi"])
    mu1, mu2 = lorentz_boost_dimuon(obs["pt"], obs["y"], obs["phi"], m0, e1cm, f1cm)
    k1, k2 = kin_from_muons(mu1), kin_from_muons(mu2)
    r1 = sim.dimuon(k1["pt"], k1["eta"], k1["phi"], sel["q1"],
                    k2["pt"], k2["eta"], k2["phi"], sel["q2"])
    r3 = sim.dimuon(k1["pt"], k1["eta"], k1["phi"], sel["q1"],
                    k2["pt"], k2["eta"], k2["phi"], sel["q2"])
    rows = []
    for rho in RHOS:
        w, g = np.sqrt(1 - rho), np.sqrt(rho)
        a1 = r1["pt1"] / k1["pt"] - 1.0
        a2 = r1["pt2"] / k2["pt"] - 1.0
        a_sh = 0.5 * ((r3["pt1"] / k1["pt"] - 1.0) + (r3["pt2"] / k2["pt"] - 1.0))
        p1 = k1["pt"] * (1.0 + w * a1 + g * a_sh)
        p2 = k2["pt"] * (1.0 + w * a2 + g * a_sh)
        m = dimuon_mass(p1, r1["eta1"], r1["phi1"], p2, r1["eta2"], r1["phi2"])
        sd = core_sd(m - m0)
        rows.append({"rho_variance_fraction": rho,
                     "amplitude_sqrt_rho": float(np.sqrt(rho)),
                     "sigma_sim_MeV": sd * 1000,
                     "anchor_MeV": anchor * 1000,
                     "ratio": sd / anchor})
        print(f"rho={rho:.2e} amp={np.sqrt(rho):.5f} "
              f"sigma={sd*1000:.3f} ratio={sd/anchor:.4f}")
    rep = {"region": region, "n_pairs": int(n), "anchor_MeV": anchor * 1000,
           "rows": rows,
           "reading": ("the width amplitude is sqrt(rho), not rho; a 0.41% "
                       "variance fraction is 6.4% amplitude and is already "
                       "excluded by the 0.64% bound, while 0.0041% variance is "
                       "0.64% amplitude and sits at the bound")}
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
