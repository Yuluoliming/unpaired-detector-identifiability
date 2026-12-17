"""Use the same-sign pairs to replace the flat combinatorial term with a measured shape.

Before this, the Z-window decomposition used three components: the Z signal, the
generated Drell-Yan continuum, and a FLAT "combinatorial" term. The flat term was
an assumption, and assumption is where the large chi2/ndf could hide.

The same-sign pairs are the standard data-driven handle on combinatorial
background: two muons of the same charge cannot come from a Z or a photon, so
their mass distribution measures the shape (and, up to a scale factor, the size)
of the pairs that are not from the signal process.

This script refits the window with the same-sign shape in place of the flat term
and reports whether chi2/ndf improves, so the question "is the template the
problem or the data?" gets an answer.

Run:  python code/ml/samesign_background.py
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
SMEAR_GEV = 1.372   # prior-deconvolution Z resolution; the templates are truth level (807 MeV free-gamma is degenerate)
CONT = Path(r"D:\otus_program_data\dimuon_anchor\zpriors") / "continuum_z.csv"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "samesign_background.json"
M0 = RESONANCES["z"].mass


def load_mass_side(directory, lo, hi, cap=6_000_000):
    """Stream one side (os/ss) of the pair dataset and return masses in [lo, hi]."""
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


def main() -> int:
    lo, hi = 70.0, 112.0
    nb = 84
    en = np.linspace(lo, hi, nb + 1)

    print("loading the two charge sides in the Z window ...")
    m_os = load_mass_side(OS_DIR, lo, hi)
    m_ss = load_mass_side(SS_DIR, lo, hi)
    print(f"  continuum template: {len(np.loadtxt(CONT, delimiter=chr(44), skiprows=1, usecols=1)):,} pairs")
    print(f"  OS: {m_os.size:,} pairs   SS: {m_ss.size:,} pairs   "
          f"SS/OS = {m_ss.size/max(m_os.size,1):.3f}")

    hd = np.histogram(m_os, bins=en)[0].astype(float)
    hss = np.histogram(m_ss, bins=en)[0].astype(float)

    rng = np.random.default_rng(7)
    sig_raw = np.load(ZPRIOR)["z__m"]
    cont_raw = np.loadtxt(CONT, delimiter=",", skiprows=1, usecols=1)
    # the templates are TRUTH LEVEL (no detector resolution); the data are not.
    # Smear them by the measured Z resolution before any shape comparison.
    sig_m = sig_raw + rng.normal(0.0, SMEAR_GEV, size=sig_raw.size)
    cont_m = cont_raw + rng.normal(0.0, SMEAR_GEV, size=cont_raw.size)
    print(f"  templates smeared by {SMEAR_GEV:.3f} GeV (the measured resolution)")
    hs = np.histogram(sig_m, bins=en)[0].astype(float)
    hc = np.histogram(cont_m, bins=en)[0].astype(float)
    hs /= max(hs.sum(), 1.0)
    hc /= max(hc.sum(), 1.0)
    hss_n = hss / max(hss.sum(), 1.0)

    def fit(use_ss: bool):
        flat = np.ones_like(hd) / hd.size
        comp = hss_n if use_ss else flat

        def nll(p):
            a, b, c = p
            pred = np.clip(a * hs + b * hc + c * comp, 1e-9, None)
            return float((pred - hd * np.log(pred)).sum())

        nd = float(hd.sum())
        best = None
        for st in ([nd*0.1, nd*0.1, nd*0.5], [nd*0.02, nd*0.3, nd*0.5],
                   [nd*0.4, nd*0.4, nd*0.2], [nd*0.7, nd*0.05, nd*0.05]):
            r = optimize.minimize(nll, st, method="Nelder-Mead",
                                  options={"maxiter": 60000, "xatol": 1e-7, "fatol": 1e-7})
            if best is None or r.fun < best.fun:
                best = r
        a, b, c = best.x
        pred = a*hs + b*hc + c*comp
        chi2 = float(((hd - pred) ** 2 / np.clip(pred, 1e-9, None)).sum())
        tot = a + b + c
        return {"signal_frac": float(a/tot), "continuum_frac": float(b/tot),
                "comb_frac": float(c/tot), "n_signal": float(a),
                "n_continuum": float(b), "n_comb": float(c),
                "S_over_B": float(a/max(b+c, 1e-9)),
                "chi2_ndf": chi2/max(len(hd)-3, 1)}

    flat_res = fit(False)
    ss_res = fit(True)
    print("\n=== component fits ===")
    for tag, r in (("flat combinatorial (before)", flat_res),
                   ("same-sign shaped (now)     ", ss_res)):
        print(f"  {tag}: signal {r['signal_frac']*100:5.1f}%  cont {r['continuum_frac']*100:5.1f}%  "
              f"comb {r['comb_frac']*100:5.1f}%  S/B {r['S_over_B']:5.2f}  chi2/ndf {r['chi2_ndf']:8.1f}")

    out = {"window_GeV": [lo, hi], "n_os": int(m_os.size), "n_ss": int(m_ss.size),
           "ss_over_os": float(m_ss.size/max(m_os.size, 1)),
           "flat_combinatorial": flat_res, "samesign_combinatorial": ss_res,
           "chi2_improvement_factor": flat_res["chi2_ndf"]/max(ss_res["chi2_ndf"], 1e-9),
           "note": ("the same-sign shape replaces the flat assumption; the normalisation "
                    "stays free, so this is a DATA-DRIVEN SHAPE with a fitted scale, not "
                    "an assumed ratio. The SS/OS ratio is reported separately.")}
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\n  chi2/ndf improvement: {out['chi2_improvement_factor']:.2f}x")
    print(f"  wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
