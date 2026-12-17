"""Decompose the Z window into Z + Drell-Yan continuum + combinatorial.

Why this exists
    Everything we said about the Z so far used a single quadratic polynomial as
    "the background". That polynomial absorbed 2.66e6 of the 3.02e6 events in the
    window, which produced the S/B = 0.03 figure and made the Z look unusable.
    But a polynomial cannot tell a PHYSICAL continuum (gamma*/DY, which we can
    generate and therefore model) from an IRREDUCIBLE combinatorial background
    (which we cannot).

    With a generated DY template the three components can be separated. If the
    continuum explains most of what the polynomial was eating, the Z's situation
    is much better than reported; if the combinatorial part dominates, the
    original conclusion stands but for a now-understood reason.

Components
    signal        : the Z prior already stored in work/zpriors/dimuon_zprior.npz
    continuum     : work/zpriors/continuum_z.csv   (MG5 p p > mu+ mu- / z, labelled)
    combinatorial : a constant in the window (no shape information available,
                    since the stream has no same-sign pairs to estimate it from)

Run:  python code/ml/continuum_decomposition.py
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
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "continuum_decomposition.json"


def main() -> int:
    m0 = RESONANCES["z"].mass
    lo, hi = 70.0, 112.0
    nb = 84
    en = np.linspace(lo, hi, nb + 1)
    ctr = 0.5 * (en[:-1] + en[1:])

    d = load_window(lo, hi, cap=4_000_000)
    hd = np.histogram(d["m"], bins=en)[0].astype(float)
    n_data = float(hd.sum())

    sig_m = np.load(ZPRIOR)["z__m"]
    hs = np.histogram(sig_m, bins=en)[0].astype(float)
    if not CONT.exists():
        print(f"MISSING {CONT} -- generate the continuum first")
        return 1
    cont_m = np.loadtxt(CONT, delimiter=",", skiprows=1, usecols=1)
    hc = np.histogram(cont_m, bins=en)[0].astype(float)
    flat = np.ones_like(hd)

    # normalise the two templates to unit area; the fit solves for yields
    hs = hs / max(hs.sum(), 1.0)
    hc = hc / max(hc.sum(), 1.0)
    flat = flat / max(flat.sum(), 1.0)

    def nll(p):
        a, b, c = p
        pred = np.clip(a * hs + b * hc + c * flat, 1e-9, None)
        return float((pred - hd * np.log(pred)).sum())

    best = None
    for start in ([n_data * 0.1, n_data * 0.1, n_data * 0.5],
                  [n_data * 0.02, n_data * 0.3, n_data * 0.5],
                  [n_data * 0.3, n_data * 0.3, n_data * 0.3]):
        r = optimize.minimize(nll, start, method="Nelder-Mead",
                              options={"maxiter": 40000, "xatol": 1e-6,
                                       "fatol": 1e-6})
        if best is None or r.fun < best.fun:
            best = r
    a, b, c = best.x
    tot = a + b + c
    frac = {"z_signal": a / tot, "dy_continuum": b / tot, "combinatorial": c / tot}
    sb = a / max(b + c, 1e-9)

    # the old single-polynomial answer, for comparison
    from plots.paper_plots import fit_data_background
    fb = fit_data_background(hd, ctr, lo, hi)
    n_bkg_poly = float(np.asarray(fb[0]).sum()) if fb is not None else float("nan")
    n_sig_poly = n_data - n_bkg_poly

    out = {
        "window_GeV": [lo, hi], "n_data": n_data,
        "n_z_signal": float(a), "n_dy_continuum": float(b),
        "n_combinatorial": float(c),
        "fractions": frac,
        "S_over_B_all_background": float(sb),
        "old_polynomial_answer": {"n_background": n_bkg_poly,
                                  "n_signal": n_sig_poly,
                                  "S_over_B": n_sig_poly / max(n_bkg_poly, 1e-9)},
        "components_are_labelled": True,
        "note": ("the continuum template comes from MG5 p p > mu+ mu- / z and is "
                 "stored separately; the combinatorial part has no shape model "
                 "because the stream provides no same-sign pairs"),
    }
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"window {lo}-{hi} GeV, {n_data:,.0f} data events")
    print(f"  Z signal      : {a:12,.0f}  ({frac['z_signal']*100:5.1f}%)")
    print(f"  DY continuum  : {b:12,.0f}  ({frac['dy_continuum']*100:5.1f}%)")
    print(f"  combinatorial : {c:12,.0f}  ({frac['combinatorial']*100:5.1f}%)")
    print(f"  S/B (all bkg) : {sb:.3f}")
    print(f"  old polynomial: S/B = {n_sig_poly/max(n_bkg_poly,1e-9):.3f}"
          f"   (signal {n_sig_poly:,.0f})")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
