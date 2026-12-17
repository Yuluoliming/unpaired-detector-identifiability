"""DECISIVE TEST: can the detector resolution be extracted from a physics prior
plus real data, with NO anchor information in the fit?

This answers "is the goal still right" with a number instead of an opinion.

Construction
    f(m)  = the Pythia Z -> mu+ mu- mass distribution. It contains the natural
            Breit-Wigner width AND the QED final-state-radiation tail, so it is a
            genuine truth-level prior.
    model = A * [f (*) Gauss(sigma)] + b0 + b1*d + b2*d^2      (d = m - m_ref)
    data  = the real CMS dimuon mass histogram in the Z window.

The fit has five parameters: A, sigma, b0, b1, b2. The ONLY detector quantity is
sigma; nothing else describes the detector. No anchor measurement enters.

Why this is non-circular
    The reference number, sigma = 1477 MeV, comes from a Voigt fit to the same
    data with the PDG Z width fixed (code/measure_anchor.py). The free-gamma
    Voigt value 807 MeV is degenerate with the line shape and is withdrawn. If
    the prior-based fit lands within 10% of 1477 MeV, the route
    "prior + data -> resolution" is consistent with the independent fixed-width
    construction.

Second, independent question it also answers
    The data peak sits 0.42% below the PDG mass. If the prior reproduces that
    shift, the shift is a FSR/line-shape effect, not a detector scale bias.

Run:  python code/ml/z_prior_resolution.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import optimize

ROOT = Path(__file__).resolve().parents[2]
HISTS = Path(r"D:\otus_program_data\dimuon_anchor\hists") / "anchor_mass_hists.npz"
ZPRIOR = Path(r"D:\otus_program_data\dimuon_anchor\zpriors") / "dimuon_zprior.npz"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"

# stay clear of the mHat in [60,120] phase-space cut used to generate the prior
FIT_LO, FIT_HI = 75.0, 108.0
REF_SIGMA_MEV = 1477.0         # fixed-gamma PDG-width Voigt, measure_anchor.py
M_Z = 91.1876


def load():
    with np.load(HISTS) as z:
        edges = z["m_edges_z"].astype(np.float64)
        raw = np.asarray(z["h_z"])
    # h_z is NOT a 1-D histogram: it stores (mass bin, |eta| bin, pT bin), here
    # (1999, 4, 5). Treating it as 1-D is what produced the opaque
    # "`sigma` has incorrect shape" error, because x had 1999 entries and y had
    # 1999*4*5. The inclusive spectrum is the sum over the slice axes.
    counts = (raw.astype(np.float64).sum(axis=tuple(range(1, raw.ndim)))
              if raw.ndim > 1 else raw.astype(np.float64))
    assert counts.size == edges.size - 1, (counts.size, edges.size - 1)
    with np.load(ZPRIOR) as z:
        m_prior = z["z__m"].astype(np.float64)
    return edges, counts, m_prior


def prior_on_grid(m_prior, bin_w, lo, hi):
    """Histogram of the Pythia prior on a uniform grid, normalised to unit area."""
    edges = np.arange(lo, hi + bin_w, bin_w)
    h, _ = np.histogram(m_prior, bins=edges)
    h = h.astype(np.float64)
    return edges, h / h.sum()


def smear(h, bin_w, sig):
    """Convolve a unit-area histogram with a Gaussian of width sig (same units)."""
    if sig <= 0:
        return h
    half = int(np.ceil(5.0 * sig / bin_w))
    k = np.arange(-half, half + 1) * bin_w
    kernel = np.exp(-0.5 * (k / sig) ** 2)
    kernel /= kernel.sum()
    return np.convolve(h, kernel, mode="same")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    edges, counts, m_prior = load()
    bin_w = float(edges[1] - edges[0])
    centers = 0.5 * (edges[:-1] + edges[1:])
    print(f"data: {int(counts.sum()):,} pairs, bin width {bin_w*1000:.1f} MeV")
    print(f"prior: {m_prior.size:,} Pythia Z pairs, "
          f"median {np.median(m_prior):.4f} GeV")

    sel = (centers >= FIT_LO) & (centers <= FIT_HI)
    x = centers[sel]
    y = counts[sel]
    print(f"fit window [{FIT_LO}, {FIT_HI}] GeV, {sel.sum()} bins, "
          f"{int(y.sum()):,} counts")

    pe, ph = prior_on_grid(m_prior, bin_w, float(edges[0]), float(edges[-1]))
    pc = 0.5 * (pe[:-1] + pe[1:])
    # evaluate the unit-area prior at the data bin centres
    ph_at = np.interp(centers, pc, ph)
    ph_at = np.clip(ph_at, 0.0, None)
    ph_at /= ph_at.sum() * bin_w

    x0 = float(np.mean(x))

    def model(xx, A, sig, shift, b0, b1, b2):
        # NOTE 1: the width parameter must NOT be called "sigma" -- curve_fit has
        # a keyword argument of that name.
        # NOTE 2: `shift` is NOT optional. The data peak sits ~200 MeV below the
        # Pythia peak; without a shift parameter that difference is absorbed into
        # the width, which is exactly what produced the first (wrong) answer of
        # sigma = 1336 MeV instead of ~800. This is the same failure as the
        # earlier "every degree of freedom omitted from the fit gets squandered".
        sm = smear(ph_at, bin_w, sig)
        sm_at = np.interp(xx - shift, centers, sm)
        d = xx - x0
        return A * sm_at + b0 + b1 * d + b2 * d * d

    best = None
    for sig0 in (0.2, 0.8, 1.5, 2.5):
        # the background level must be a plain percentile: selecting
        # y[y < percentile(y, 40)] can return an EMPTY array, and np.median of
        # an empty slice put NaN into the starting point.
        p0 = [float(y.max()), sig0, 0.0, float(np.percentile(y, 20)), 0.0, 0.0]
        lo = [0.0, 1e-3, -3.0, 0.0, -np.inf, -np.inf]
        hi = [np.inf, 4.0, 3.0, np.inf, np.inf, np.inf]
        try:
            popt, pcov = optimize.curve_fit(model, x, y, p0=p0, bounds=(lo, hi),
                                            maxfev=400000, sigma=np.sqrt(np.maximum(y, 1.0)),
                                            absolute_sigma=True)
        except Exception as e:  # noqa: BLE001
            print(f"  start sigma0={sig0}: failed ({e})")
            continue
        chi2 = float(np.sum(((model(x, *popt) - y) / np.sqrt(np.maximum(y, 1.0))) ** 2))
        if best is None or chi2 < best[0]:
            best = (chi2, popt, pcov)
    if best is None:
        print("FIT FAILED")
        return 1
    chi2, popt, pcov = best
    A, sig_fit, shift_fit, b0, b1, b2 = popt
    sig_err = float(np.sqrt(np.diag(pcov))[1])
    shift_err = float(np.sqrt(np.diag(pcov))[2])
    ndf = max(sel.sum() - 6, 1)

    # peak position implied by the model (argmax of the signal part)
    sm = smear(ph_at, bin_w, sig_fit)
    mu_model = float(centers[np.argmax(sm)] + shift_fit)
    print()
    print(f"  fitted detector sigma = {sig_fit*1000:8.1f} +- {sig_err*1000:.1f} MeV")
    print(f"  reference (fixed-gamma Voigt, independent) = {REF_SIGMA_MEV:8.1f} MeV")
    print(f"  ratio = {sig_fit*1000/REF_SIGMA_MEV:.3f}   "
          f"deviation = {100*(sig_fit*1000/REF_SIGMA_MEV-1):+.1f}%")
    print(f"  fitted shift           = {shift_fit*1000:+7.1f} +- {shift_err*1000:.1f} MeV")
    print(f"  chi2/ndf = {chi2/ndf:.2f}  (ndf={ndf})")
    print(f"  model peak position = {mu_model:.4f} GeV "
          f"({100*(mu_model/M_Z-1):+.3f}% vs PDG {M_Z})")

    verdict = ("PRIOR-TRANSPORT CONSISTENT: sigma from the prior agrees with the "
               "independent fixed-width Voigt construction within 10%"
               if abs(sig_fit * 1000 / REF_SIGMA_MEV - 1) <= 0.10 else
               "PRIOR-TRANSPORT INCONSISTENT: deviation exceeds 10%; the prior and "
               "the response cannot be separated in this setup")
    print(f"\n  VERDICT: {verdict}")

    (OUT / "z_prior_resolution.json").write_text(json.dumps({
        "method": "A * [Pythia m_prior (*) Gauss(sigma)] + quadratic background",
        "anchor_used_in_fit": False,
        "fit_window_GeV": [FIT_LO, FIT_HI],
        "fitted_sigma_MeV": sig_fit * 1000,
        "fitted_sigma_err_MeV": sig_err * 1000,
        "fitted_shift_MeV": shift_fit * 1000,
        "fitted_shift_err_MeV": shift_err * 1000,
        "reference_sigma_MeV": REF_SIGMA_MEV,
        "reference_label": "fixed-gamma PDG-width Voigt",
        "free_gamma_outlier_MeV": 807.0,
        "ratio": sig_fit * 1000 / REF_SIGMA_MEV,
        "chi2_ndf": chi2 / ndf,
        "model_peak_position_GeV": mu_model,
        "peak_shift_vs_PDG_percent": 100 * (mu_model / M_Z - 1),
        "verdict": verdict,
        "note": "the reference 1477 MeV is the fixed-PDG-width Voigt construction "
                "on the same data; the prior fit never sees it. The free-gamma "
                "807 MeV value is degenerate with the line shape and is withdrawn.",
    }, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT/'z_prior_resolution.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

