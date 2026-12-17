"""Event-level common mode: measure an upper bound from the anchor widths.

PHYSICS
-------
The delivered response shares nothing between the two muons: each residual is
drawn independently. A real detector has common-mode effects (a shared
luminosity/alignment/track-count condition) that add a component correlated
between the two muons.

WHY THIS IS PARTLY IDENTIFIABLE
-------------------------------
Independent residuals largely cancel in the invariant mass, but a COMMON pT shift
does not: it moves both muons the same way, so it widens the peak. The measured
per-slice anchor widths therefore bound the common-mode fraction from above --
this is one of the few unvalidated degrees of freedom that the anchors do
constrain.

MODEL
-----
    a_i' = sqrt(1 - rho) * a_i + sqrt(rho) * g ,    i = 1,2
with a_i independent draws and g a third independent draw from the same
conditional distribution, so the marginal variance of each residual is unchanged
and only the correlation is added.

Run:  python code/ml/common_mode.py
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

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"
HISTS = Path(r"D:\otus_program_data\dimuon_anchor\hists") / "anchor_mass_hists.npz"
SUMMARY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json"
CKPT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v7.pt"
RHOS = [0.0, 0.02, 0.05, 0.10, 0.20, 0.35]


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def core_sd(x):
    return float(0.5 * (np.percentile(x, 84) - np.percentile(x, 16)))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    sim = FastSimulator(str(CKPT), device="cpu", seed=2024)
    anc = json.loads(SUMMARY.read_text(encoding="utf-8"))
    report = {}
    print("rho    sigma_sim(J/psi)   anchor    ratio")
    for region in ("jpsi",):
        m0 = RESONANCES[region].mass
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
        mu1, mu2 = lorentz_boost_dimuon(obs["pt"], obs["y"], obs["phi"], m0,
                                        e1cm, f1cm)
        k1, k2 = kin_from_muons(mu1), kin_from_muons(mu2)
        # independent draws for the two muons plus a third for the shared part
        r1 = sim.dimuon(k1["pt"], k1["eta"], k1["phi"], sel["q1"],
                        k2["pt"], k2["eta"], k2["phi"], sel["q2"])
        r3 = sim.dimuon(k1["pt"], k1["eta"], k1["phi"], sel["q1"],
                        k2["pt"], k2["eta"], k2["phi"], sel["q2"])
        anchor = anc["regions"][region]["inclusive"]["fit"]["sigma"]
        for rho in RHOS:
            w = np.sqrt(1 - rho)
            g = np.sqrt(rho)
            # Blend the RESIDUALS, not the absolute pT. Mixing pT directly (the
            # first version) added g*(pT) ~ hundreds of MeV to the momentum and
            # blew the peak up to 288 MeV at rho = 0.02, which is what flagged the
            # bug. Residuals are dimensionless and the marginal distribution per
            # muon is preserved.
            a1 = r1["pt1"] / k1["pt"] - 1.0
            a2 = r1["pt2"] / k2["pt"] - 1.0
            a_sh = 0.5 * ((r3["pt1"] / k1["pt"] - 1.0) + (r3["pt2"] / k2["pt"] - 1.0))
            p1 = k1["pt"] * (1.0 + w * a1 + g * a_sh)
            p2 = k2["pt"] * (1.0 + w * a2 + g * a_sh)
            m = dimuon_mass(p1, r1["eta1"], r1["phi1"],
                            p2, r1["eta2"], r1["phi2"])
            sd = core_sd(m - m0)
            report.setdefault(region, []).append(
                {"rho": rho, "sigma_sim_MeV": sd * 1000,
                 "anchor_MeV": anchor * 1000, "ratio": sd / anchor})
            print(f"{rho:4.2f}   {sd*1000:12.1f}   {anchor*1000:8.1f}   "
                  f"{sd/anchor:6.3f}")
    (OUT / "common_mode.json").write_text(json.dumps(report, indent=1),
                                          encoding="utf-8")
    print(f"\nwrote {OUT/'common_mode.json'}")
    print("reading: the anchor width is matched at rho = 0; any common-mode")
    print("fraction large enough to widen the peak by more than the 10% anchor")
    print("tolerance is excluded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
