"""Scan the Z-window template smearing width against the decomposition chi2.

Why this exists
    The paper's Z-window decomposition smeared both truth-level templates by
    807 MeV -- the Gaussian part of a Voigt fit with a free Lorentzian width
    (gamma = 1.998). Section 8 of docs/ml/03_goal_reassessment.md retracts that
    number: with gamma fixed to the PDG value the same data prefer 1477 MeV, and
    a Pythia line shape convolved with a Gaussian gives 1343 MeV at
    chi2/ndf = 2.97. The paper's residual chi2/ndf ~ 1500 at 807 MeV may
    therefore be a template-width artefact rather than the LO Drell-Yan shape.

    This script refits the three-component decomposition for a grid of smearing
    widths, with the flat and the same-sign combinatorial terms, and records
    chi2/ndf and the signal fraction. It is the direct test of the attribution.

Run:  python code/ml/z_smearing_scan.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import optimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from otus_core import RESONANCES  # noqa: E402

OS_DIR = Path(r"D:\otus_program_data\dimuon_anchor\datasets") / "dimuon_pairs_v1"
SS_DIR = Path(r"D:\otus_program_data\dimuon_anchor\datasets") / "dimuon_pairs_ss_v1"
ZPRIOR = Path(r"D:\otus_program_data\dimuon_anchor\zpriors") / "dimuon_zprior.npz"
CONT = Path(r"D:\otus_program_data\dimuon_anchor\zpriors") / "continuum_z.csv"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "z_smearing_scan.json"
M0 = RESONANCES["z"].mass

SIGMAS = (0.0, 0.807, 1.0, 1.343, 1.372, 1.477, 1.7)


def load_mass_side(directory, lo, hi, cap=6_000_000):
    """Stream one charge side and return masses in [lo, hi] (same loader as
    code/ml/samesign_background.py)."""
    acc = []
    for f in sorted(Path(directory).glob("part-*.npz")):
        with np.load(f) as z:
            m = z["m"]
            sel = (m >= lo) & (m <= hi)
            if sel.any():
                acc.append(m[sel])
        if sum(a.size for a in acc) >= cap:
            break
    return np.concatenate(acc) if acc else np.zeros(0)


def fit_components(hd, hs, hc, comp):
    """Unbinned Poisson fit of a*hs + b*hc + c*comp; returns yields and chi2/ndf."""
    def nll(p):
        a, b, c = p
        pred = np.clip(a * hs + b * hc + c * comp, 1e-9, None)
        return float((pred - hd * np.log(pred)).sum())

    nd = float(hd.sum())
    best = None
    for st in ([nd * 0.1, nd * 0.1, nd * 0.5],
               [nd * 0.02, nd * 0.3, nd * 0.5],
               [nd * 0.4, nd * 0.4, nd * 0.2],
               [nd * 0.7, nd * 0.05, nd * 0.05]):
        r = optimize.minimize(nll, st, method="Nelder-Mead",
                              options={"maxiter": 60000, "xatol": 1e-7,
                                       "fatol": 1e-7})
        if best is None or r.fun < best.fun:
            best = r
    a, b, c = best.x
    pred = a * hs + b * hc + c * comp
    chi2 = float(((hd - pred) ** 2 / np.clip(pred, 1e-9, None)).sum())
    tot = a + b + c
    return {"signal_frac": float(a / tot), "continuum_frac": float(b / tot),
            "comb_frac": float(c / tot), "S_over_B": float(a / max(b + c, 1e-9)),
            "chi2_ndf": chi2 / max(len(hd) - 3, 1)}


def main() -> int:
    lo, hi = 70.0, 112.0
    nb = 84
    en = np.linspace(lo, hi, nb + 1)

    print("loading OS and SS windows ...")
    m_os = load_mass_side(OS_DIR, lo, hi)
    m_ss = load_mass_side(SS_DIR, lo, hi)
    print(f"  OS {m_os.size:,}   SS {m_ss.size:,}   SS/OS {m_ss.size/max(m_os.size,1):.3f}")

    hd = np.histogram(m_os, bins=en)[0].astype(float)
    hss = np.histogram(m_ss, bins=en)[0].astype(float)
    flat = np.ones_like(hd) / hd.size
    ss_n = hss / max(hss.sum(), 1.0)

    sig_raw = np.load(ZPRIOR)["z__m"]
    cont_raw = np.loadtxt(CONT, delimiter=",", skiprows=1, usecols=1)

    rows = []
    for s in SIGMAS:
        rng = np.random.default_rng(7)
        if s > 0:
            sig_m = sig_raw + rng.normal(0.0, s, size=sig_raw.size)
            cont_m = cont_raw + rng.normal(0.0, s, size=cont_raw.size)
        else:
            sig_m, cont_m = sig_raw, cont_raw
        hs = np.histogram(sig_m, bins=en)[0].astype(float)
        hc = np.histogram(cont_m, bins=en)[0].astype(float)
        hs /= max(hs.sum(), 1.0)
        hc /= max(hc.sum(), 1.0)
        rf = fit_components(hd, hs, hc, flat)
        rs = fit_components(hd, hs, hc, ss_n)
        rows.append({"sigma_smear_GeV": s, "flat": rf, "samesign": rs})
        print(f"  smear {s:.3f} GeV  flat chi2/ndf {rf['chi2_ndf']:8.1f} "
              f"(S/B {rf['S_over_B']:.2f})   SS chi2/ndf {rs['chi2_ndf']:8.1f} "
              f"(S/B {rs['S_over_B']:.2f})")

    out = {
        "window_GeV": [lo, hi], "n_bins": nb,
        "n_os": int(m_os.size), "n_ss": int(m_ss.size),
        "sigmas_GeV": list(SIGMAS),
        "rows": rows,
        "note": ("Each sigma is an additional Gaussian applied to BOTH truth-level "
                 "templates (Z prior and DY continuum), matching "
                 "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/samesign_background.py at 0.807 GeV. The same random "
                 "draw (seed 7) is reused at every sigma so the curve is smooth."),
    }
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
