"""Robustness of the three-component decomposition before believing it.

The first pass gave S/B ~ 3 for the Z window against a polynomial's 0.002. A
claim that large needs to survive variations that it could be an artefact of:

  1. window choice       -- a wider or narrower window changes how much the
                            templates overlap
  2. template normalisation -- unit-area templates plus free yields should make
                            this irrelevant; verify
  3. fit quality         -- chi2/ndf of the best fit
  4. starting point      -- different starts must converge to the same yields
  5. resolution smearing -- the signal template is truth-level; smear it with the
                            measured resolution before fitting, otherwise the
                            signal template is too narrow and the fit compensates
                            by growing the continuum

Item 5 matters most: our continuum template went through Pythia (which adds QED
radiation but no detector resolution), and the signal template likewise. The
data carry detector resolution. Fitting an unsmeared template to smeared data
would bias the fractions.

Run:  python code/ml/continuum_robustness.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import optimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.spectra_closure import load_window  # noqa: E402
from otus_core import RESONANCES  # noqa: E402

ZPRIOR = Path(r"D:\otus_program_data\dimuon_anchor\zpriors") / "dimuon_zprior.npz"
CONT = Path(r"D:\otus_program_data\dimuon_anchor\zpriors") / "continuum_z.csv"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "continuum_robustness.json"
M0 = RESONANCES["z"].mass


def smear_template(masses, sigma):
    """Apply an additional Gaussian resolution to a truth-level template."""
    return masses + np.random.default_rng(3).normal(0.0, sigma, size=masses.size)


def fit_window(lo, hi, nb, sig_m, cont_m, sigma_smear=0.0):
    en = np.linspace(lo, hi, nb + 1)
    d = load_window(lo, hi, cap=4_000_000)
    hd = np.histogram(d["m"], bins=en)[0].astype(float)

    s = smear_template(sig_m, sigma_smear) if sigma_smear > 0 else sig_m
    c = smear_template(cont_m, sigma_smear) if sigma_smear > 0 else cont_m
    hs = np.histogram(s, bins=en)[0].astype(float)
    hc = np.histogram(c, bins=en)[0].astype(float)
    flat = np.ones_like(hd)
    hs /= max(hs.sum(), 1.0); hc /= max(hc.sum(), 1.0); flat /= flat.sum()

    def nll(p):
        a, b, cc = p
        pred = np.clip(a * hs + b * hc + cc * flat, 1e-9, None)
        return float((pred - hd * np.log(pred)).sum())

    nd = float(hd.sum())
    best = None
    stems = ([nd*0.1, nd*0.1, nd*0.5], [nd*0.02, nd*0.3, nd*0.5],
             [nd*0.4, nd*0.4, nd*0.2], [nd*0.7, nd*0.05, nd*0.05])
    for st in stems:
        r = optimize.minimize(nll, st, method="Nelder-Mead",
                              options={"maxiter": 60000, "xatol": 1e-7, "fatol": 1e-7})
        if best is None or r.fun < best.fun:
            best = r
    a, b, c = best.x
    pred = a*hs + b*hc + c*flat
    chi2 = float(((hd - pred) ** 2 / np.clip(pred, 1e-9, None)).sum())
    ndf = max(len(hd) - 3, 1)
    tot = a + b + c
    starts = []
    for st in stems:
        r = optimize.minimize(nll, st, method="Nelder-Mead",
                              options={"maxiter": 60000, "xatol": 1e-7, "fatol": 1e-7})
        starts.append([float(r.x[i] / max(r.x.sum(), 1e-9)) for i in range(3)])
    return {"window": [lo, hi], "n_bins": nb, "n_data": nd,
            "frac_signal": float(a/tot), "frac_continuum": float(b/tot),
            "frac_comb": float(c/tot), "S_over_B": float(a/max(b+c, 1e-9)),
            "chi2_ndf": chi2/ndf, "start_spread_signal": float(np.ptp([s[0] for s in starts]))}


def main() -> int:
    sig_m = np.load(ZPRIOR)["z__m"]
    cont_m = np.loadtxt(CONT, delimiter=",", skiprows=1, usecols=1)
    rep = {}

    print("=== 1. window choice ===")
    rep["windows"] = []
    for lo, hi, nb in ((70, 112, 84), (60, 130, 140), (80, 105, 100),
                       (85, 98, 65), (75, 110, 70)):
        r = fit_window(lo, hi, nb, sig_m, cont_m)
        rep["windows"].append(r)
        print(f"  {lo:3d}-{hi:3d} GeV  signal {r['frac_signal']*100:5.1f}%  "
              f"cont {r['frac_continuum']*100:5.1f}%  comb {r['frac_comb']*100:4.1f}%  "
              f"S/B {r['S_over_B']:5.2f}  chi2/ndf {r['chi2_ndf']:6.2f}  "
              f"start spread {r['start_spread_signal']:.4f}")

    print("\n=== 2. resolution smearing of the templates (the real test) ===")
    rep["smearing"] = []
    for s in (0.4, 0.6, 0.807, 1.0, 1.3):
        r = fit_window(70, 112, 84, sig_m, cont_m, sigma_smear=s)
        rep["smearing"].append({**r, "sigma_smear_GeV": s})
        print(f"  smear {s:.3f} GeV  signal {r['frac_signal']*100:5.1f}%  "
              f"cont {r['frac_continuum']*100:5.1f}%  comb {r['frac_comb']*100:4.1f}%  "
              f"S/B {r['S_over_B']:5.2f}  chi2/ndf {r['chi2_ndf']:6.2f}")

    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    print("\nkey: the smeared templates are the honest comparison. If the signal")
    print("fraction survives a 0.8 GeV smear (the measured resolution) with a")
    print("reasonable chi2, the S/B ~ 3 statement is real.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
