"""x -> z -> x cycle closure (gate G-E2).

The encoder maps a reconstructed pair onto a truth estimate; the decoder maps a
truth back onto a reconstruction. Composing them on the SAME event must return
the original reconstruction up to the resolution of one more smearing.

What is compared
    x        the original reconstructed pair
    x_hat    decode(encode(x))
    * per-muon pT and mass residuals between x and x_hat
    * KS distance of the (m - m0) shapes -- the cycle must NOT broaden or shift
      the peak, only add the resolution once more

A cycle that narrows the peak is over-correcting (the encoder is throwing away
the measurement); one that widens it by more than sqrt(2) is losing information.

Run:  python code/ml/cycle_test.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from otus_core import RESONANCES  # noqa: E402
from ml.encoder import BayesEncoder  # noqa: E402
from ml.encoder_kinfit import CKPT, encode_kinfit, load_kin  # noqa: E402
from ml.encoder_pair import dimuon_mass  # noqa: E402
from ml.fastsim import FastSimulator  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"
HISTS = Path(r"D:\otus_program_data\dimuon_anchor\hists") / "anchor_mass_hists.npz"


def ks(a, b, grid):
    ha, _ = np.histogram(a, bins=grid)
    hb, _ = np.histogram(b, bins=grid)
    if ha.sum() == 0 or hb.sum() == 0:
        return float("nan")
    return float(np.max(np.abs(np.cumsum(ha / ha.sum()) - np.cumsum(hb / hb.sum()))))


def core_sd(x):
    """Robust width: half the 16-84 percentile range."""
    return float(0.5 * (np.percentile(x, 84) - np.percentile(x, 16)))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    sim = FastSimulator(str(CKPT), device="cpu", seed=2024)
    rep = {}
    print(f"{'region':7s} {'KS(m-m0)':>9s} {'sd x':>9s} {'sd x_hat':>9s} "
          f"{'widening':>9s} {'dpt rms':>9s}")
    for region in ("jpsi", "psi2s", "ups1s"):
        m0 = RESONANCES[region].mass
        e = np.load(HISTS)[f"m_edges_{region}"]
        kin = load_kin(float(e[0]), float(e[-1]), cap=200_000)
        rng = np.random.default_rng(3)
        n = min(60_000, kin["pt1"].size)
        t = rng.choice(kin["pt1"].size, n, replace=False)
        sel = {k: v[t] for k, v in kin.items()
               if k in ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2")}
        # The cycle must be run on SIMULATED events. A first version cycled the
        # raw data window, which is background dominated (core sd 174 MeV against
        # an anchor sigma of 31 MeV), and compared its mass spread against the
        # encoder output whose mass is forced to m0 -- two different populations.
        # Truth is built at the PDG mass from the observed kinematics, then the
        # decoder produces the reconstruction that the cycle starts from.
        from otus_core import kin_from_muons, lorentz_boost_dimuon
        from ml.fastsim import pair_observables
        obs = pair_observables(sel["pt1"], sel["eta1"], sel["phi1"],
                               sel["pt2"], sel["eta2"], sel["phi2"])
        e1cm = 0.5 * (sel["eta1"] - sel["eta2"])
        f1cm = (sel["phi1"] - obs["phi"] + np.pi) % (2 * np.pi) - np.pi
        mu1, mu2 = lorentz_boost_dimuon(obs["pt"], obs["y"], obs["phi"], m0,
                                        e1cm, f1cm)
        k1, k2 = kin_from_muons(mu1), kin_from_muons(mu2)
        r0 = sim.dimuon(k1["pt"], k1["eta"], k1["phi"], sel["q1"],
                        k2["pt"], k2["eta"], k2["phi"], sel["q2"])
        x = {"pt1": r0["pt1"], "eta1": r0["eta1"], "phi1": r0["phi1"],
             "q1": sel["q1"], "pt2": r0["pt2"], "eta2": r0["eta2"],
             "phi2": r0["phi2"], "q2": sel["q2"]}
        truth = {"pt1": k1["pt"], "pt2": k2["pt"]}
        enc = BayesEncoder(str(CKPT), region=region)
        z = encode_kinfit(enc, x, m0)
        xh = sim.dimuon(z["pt1"], z["eta1"], z["phi1"], z["q1"],
                        z["pt2"], z["eta2"], z["phi2"], z["q2"])
        m_x = dimuon_mass(x["pt1"], x["eta1"], x["phi1"],
                          x["pt2"], x["eta2"], x["phi2"])
        m_h = dimuon_mass(xh["pt1"], xh["eta1"], xh["phi1"],
                          xh["pt2"], xh["eta2"], xh["phi2"])
        grid = np.linspace(-6 * (m0 * 0.02), 6 * (m0 * 0.02), 30)
        k = ks(m_x - m0, m_h - m0, grid)
        sd_x, sd_h = core_sd(m_x - m0), core_sd(m_h - m0)
        dp = 0.5 * (np.std((xh["pt1"] - x["pt1"]) / x["pt1"])
                    + np.std((xh["pt2"] - x["pt2"]) / x["pt2"]))
        ok = 0.8 <= sd_h / sd_x <= 1.45 and k < 0.25
        print(f"{region:7s} {k:9.3f} {sd_x*1000:9.1f} {sd_h*1000:9.1f} "
              f"{sd_h/sd_x:9.3f} {dp*100:8.3f}%  "
              f"[{'PASS' if ok else 'FAIL'}]")
        rep[region] = {"ks_mm0": k, "sd_x_MeV": sd_x * 1000,
                       "truth_pt_rms": float(0.5 * (np.std(z["pt1"] / truth["pt1"] - 1)
                                                    + np.std(z["pt2"] / truth["pt2"] - 1))),
                       "sd_xhat_MeV": sd_h * 1000, "widening": sd_h / sd_x,
                       "dpt_rms": float(dp), "verdict": "PASS" if ok else "FAIL",
                       "n": int(n)}
    npass = sum(1 for v in rep.values() if v["verdict"] == "PASS")
    print(f"\n  {npass}/{len(rep)} regions PASS the cycle gate")
    (OUT / "cycle_test.json").write_text(json.dumps(rep, indent=1),
                                         encoding="utf-8")
    print(f"wrote {OUT/'cycle_test.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
