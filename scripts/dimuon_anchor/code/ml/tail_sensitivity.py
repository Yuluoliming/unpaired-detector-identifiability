"""Tail-parameter sensitivity: turn an unvalidated degree of freedom into a
quantified systematic band.

The detector tails cannot be identified from the resonance anchors (measured:
`docs/ml/01_simulator_validation.md`; a 15.6% change in the tail fraction is
invisible in the mass spectrum). That does not mean their impact is unknown: if
the observables move very little when the tail parameters are varied over their
whole prior range, the tail uncertainty is bounded even though the tails
themselves are not measured.

Scanned
    f_tail_max   the cap on the total tail weight       (prior: 0.12)
    ladder r     the tail component's scale multiplier  (prior: 1.0, 1.5)
    plus an aggressive r = 2.2 that is OUTSIDE the admissible region, included
    to show what the exclusion is protecting against.

Reported per setting
    * per-slice sigma_sim / sigma_anchor for the J/psi anchor slices
    * the pair pT spectrum KS against the nominal setting

Run:  python code/ml/tail_sensitivity.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from otus_core import RESONANCES, kin_from_muons, lorentz_boost_dimuon  # noqa: E402
from ml.encoder_kinfit import load_kin  # noqa: E402
from ml.encoder_pair import dimuon_mass  # noqa: E402
from ml.fastsim import FastSimulator, pair_observables  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"
HISTS = Path(r"D:\otus_program_data\dimuon_anchor\hists") / "anchor_mass_hists.npz"
SUMMARY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json"
CKPT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v7.pt"
SETTINGS = [
    ("nominal", 0.12, (1.0, 1.5)),
    ("no_tail", 0.00, (1.0, 1.5)),
    ("half_tail", 0.06, (1.0, 1.5)),
    ("short_tail", 0.12, (1.0, 1.2)),
    ("long_tail", 0.12, (1.0, 1.8)),
    ("outside_prior", 0.12, (1.0, 2.2)),
]


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def core_sd(x):
    return float(0.5 * (np.percentile(x, 84) - np.percentile(x, 16)))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    anc = json.loads(SUMMARY.read_text(encoding="utf-8"))
    region = "jpsi"
    m0 = RESONANCES[region].mass
    anchor_sig = anc["regions"][region]["inclusive"]["fit"]["sigma"]
    e = np.load(HISTS)[f"m_edges_{region}"]
    kin = load_kin(float(e[0]), float(e[-1]), cap=150_000)
    rng = np.random.default_rng(9)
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

    grid = np.linspace(0, 15, 26)
    nominal_pt = None
    report = {}
    print(f"{'setting':14s} {'f_tail':>7s} {'ladder':>9s} {'sigma/anc':>10s} "
          f"{'KS(pt)':>8s}")
    for name, fmax, ladder in SETTINGS:
        sim = FastSimulator(str(CKPT), device="cpu", seed=2024)
        with torch.no_grad():
            sim.model.f_tail_max.fill_(fmax)
            sim.model.scale_ladder.copy_(torch.tensor(ladder, dtype=torch.float32))
        r = sim.dimuon(k1["pt"], k1["eta"], k1["phi"], sel["q1"],
                       k2["pt"], k2["eta"], k2["phi"], sel["q2"])
        m = dimuon_mass(r["pt1"], r["eta1"], r["phi1"],
                        r["pt2"], r["eta2"], r["phi2"])
        pr = pair_observables(r["pt1"], r["eta1"], r["phi1"],
                              r["pt2"], r["eta2"], r["phi2"])["pt"]
        sig = core_sd(m - m0)
        if nominal_pt is None:
            nominal_pt = pr
            ks_pt = 0.0
        else:
            h1, _ = np.histogram(nominal_pt, bins=grid)
            h2, _ = np.histogram(pr, bins=grid)
            ks_pt = float(np.max(np.abs(np.cumsum(h1 / h1.sum())
                                        - np.cumsum(h2 / h2.sum()))))
        report[name] = {"f_tail_max": fmax, "ladder": list(ladder),
                        "sigma_sim_MeV": sig * 1000,
                        "anchor_MeV": anchor_sig * 1000,
                        "ratio": sig / anchor_sig, "ks_pt_vs_nominal": ks_pt}
        print(f"{name:14s} {fmax:7.2f} {str(ladder):>9s} {sig/anchor_sig:10.3f} "
              f"{ks_pt:8.3f}")

    ratios = [v["ratio"] for v in report.values()]
    band = (max(ratios) - min(ratios)) / 2
    print(f"\n  sigma_m spread over the whole tail prior range: +-{band*100:.1f}% of"
          f" the anchor width")
    print(f"  (anchor tolerance is 10%, so the tail prior alone consumes "
          f"{band/0.10*100:.0f}% of it)")
    report["_summary"] = {"sigma_ratio_min": min(ratios),
                          "sigma_ratio_max": max(ratios),
                          "half_spread": band}
    (OUT / "tail_sensitivity.json").write_text(json.dumps(report, indent=1),
                                               encoding="utf-8")
    print(f"wrote {OUT/'tail_sensitivity.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
