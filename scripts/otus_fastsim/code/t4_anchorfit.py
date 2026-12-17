# -*- coding: utf-8 -*-
"""Peak-position fit core for T4/E1, copied from the dimuon_anchor anchor fit.

PROVENANCE (task rule R1)
  source file : C:\\Users\\AhrixMarin\\Desktop\\otus_program\\scripts\\dimuon_anchor\\code\\measure_anchor.py
  sha256      : 49C01C5286EFA8EC6654DB36851670D02C1AC568514577A0E1C7AEE7ECCA5108
  role        : measure_anchor.py writes results/anchoring/summary.json;
                code/tables/make_tables_round5.py (sha256 D08F236370A719F9E0AEFBB326922173F5982724D748777AF2ED4616BC53526C,
                line 99 writes results/tables/anchors_jpsi_v1.csv) only reformats
                summary.json -> regions.<k>.slices[].fit (mu, sigma, sigma_err, yield_events,
                tail_frac_3sig) and does no fitting itself.  So the fit function that
                actually produces the anchor table is the one in measure_anchor.py.

COPIED (scope of the copy)
  * gauss_model(x0, kind)            peak = Gaussian (kind="gauss") or Voigt (kind="voigt")
                                     + QUADRATIC background b0 + b1*(x-x0) + b2*(x-x0)^2
  * sideband_width(centers, counts, sb, frac=0.3415)   non-parametric width cross-check
  * fit_slice(counts, centers, spec, kind, tag, pdg)   window cut, initial values, bounds,
                                     curve_fit call, fitted quantities, quality flags
  * REGIONS for the three resonances E1 needs (J/psi, Upsilon(1S), Z) -- the source also
    has psi2s / ups2s entries, dropped here because E1 does not use them.
  * Resonance masses hardcoded from the source's otus_core.physics.RESONANCES:
    jpsi 3.096900, ups1s 9.46030, z 91.1876 (the source imports them from that module,
    which is not part of this repository).

NOT COPIED
  measure_anchor.main(): reading the npz shards, the |eta| x pT cell histogramming and the
  summary.json writer.  E1 does its own binning in code/t4_e1_*.py.
  The numerical behaviour (model form, p0, bounds, curve_fit call, failure handling) is
  unchanged; the only additions are bookkeeping fields ("converged", "error") and a public
  wrapper fit_hist().

NOTE ON THE MODEL (relevant for E1)
  * J/psi and Upsilon(1S): Gaussian + quadratic background (natural width negligible).
  * Z: Voigt profile + quadratic background (natural width not negligible); the Gaussian
    part of the Voigt is reported as "sigma", the Lorentzian part as "gamma".
  * The source fits BINNED counts with scipy.optimize.curve_fit and WITHOUT bin errors
    (unweighted least squares over histogram bins).  The parameter errors returned are
    curve_fit's pcov-based errors (absolute_sigma=False, i.e. scaled by the residual
    variance).  This differs from T3 V6 (Poisson-weighted binned chi2, BW(x)Gauss + linear
    background); E1 keeps the anchor model because E1 is the anchor-side measurement.
"""
from __future__ import annotations

import numpy as np
from scipy import optimize, special

# --------------------------------------------------------------------------- #
# masses used by the source (otus_core.physics.RESONANCES)
# --------------------------------------------------------------------------- #
RESONANCES = {
    "jpsi":   {"mass": 3.096900},
    "ups1s":  {"mass": 9.460300},
    "z":      {"mass": 91.187600},
}

# source: measure_anchor.REGIONS (only the three resonances E1 uses)
REGIONS = {
    "jpsi":  dict(m_edges=np.arange(2.55, 3.60, 0.0005), fit=(2.60, 3.55),
                  sb=((2.60, 2.85), (3.30, 3.55)), natural=0.0),
    "ups1s": dict(m_edges=np.arange(9.00, 9.92, 0.0010), fit=(9.10, 9.86),
                  sb=((9.10, 9.25), (9.65, 9.86)), natural=0.0),
    "z":     dict(m_edges=np.arange(72.0, 112.0, 0.02), fit=(76.0, 106.0),
                  sb=((76.0, 82.0), (100.0, 106.0)), natural=2.4952),
}

M_LO = {k: v["m_edges"][0] for k, v in REGIONS.items()}
M_HI = {k: v["m_edges"][-1] for k, v in REGIONS.items()}

FIT_ERRORS: list[str] = []


# --------------------------------------------------------------------------- #
# fit models: x0 is a captured constant, never a fitted parameter
# --------------------------------------------------------------------------- #
def gauss_model(x0, kind="gauss"):
    """Peak + *quadratic* background (verbatim from measure_anchor.py)."""
    if kind == "voigt":
        def f(x, A, mu, sig, gam, b0, b1, b2):
            d = x - x0
            return (A * special.voigt_profile(x - mu, sig, gam)
                    + b0 + b1 * d + b2 * d * d)
        return f

    def f(x, A, mu, sig, b0, b1, b2):
        d = x - x0
        return (A * np.exp(-0.5 * ((x - mu) / sig) ** 2)
                + b0 + b1 * d + b2 * d * d)
    return f


def sideband_width(centers, counts, sb, frac=0.3415):
    """Non-parametric central width with a flat sideband background subtracted."""
    bkg_density = np.concatenate([
        counts[(centers >= lo) & (centers < hi)] for lo, hi in sb
    ])
    if bkg_density.size == 0:
        return None
    b = float(np.median(bkg_density))
    sig_data = np.clip(counts - b, 0.0, None)
    tot = sig_data.sum()
    if tot <= 0:
        return None
    cdf = np.cumsum(sig_data) / tot
    lo_q = np.interp(0.5 - frac / 2, cdf, centers)
    hi_q = np.interp(0.5 + frac / 2, cdf, centers)
    med = np.interp(0.5, cdf, centers)
    return {"median": float(med), "half_width": float(0.5 * (hi_q - lo_q)),
            "bkg_per_bin": b, "signal_yield": float(tot)}


def fit_slice(counts, centers, spec, kind="gauss", tag="", pdg=None):
    """Fit one mass slice (verbatim from measure_anchor.py, plus bookkeeping)."""
    lo, hi = spec["fit"]
    m = (centers >= lo) & (centers <= hi)
    x = centers[m]
    y = counts[m].astype(np.float64)
    binw = float(centers[1] - centers[0])
    res = {"n_window": float(y.sum())}
    if y.sum() < 500:
        res["fit"] = None
        res["converged"] = False
        res["error"] = "n_window<500"
        return res
    x0 = float(np.mean(x))
    f = gauss_model(x0, kind)
    base = float(np.median(np.sort(y)[: max(3, len(y) // 6)]))
    peak = float(max(y.max() - base, 1.0))
    if kind == "voigt":
        p0 = [peak, float(x[np.argmax(y)]), 1.0, 1.2, base, 0.0, 0.0]
        bnd = ([0.0, lo, 0.05, 0.05, 0.0, -np.inf, -np.inf],
               [np.inf, hi, 15.0, 25.0, np.inf, np.inf, np.inf])
    else:
        width_guess = max(0.005, 0.02 * (hi - lo) / 2.0)
        p0 = [peak, float(x[np.argmax(y)]), width_guess, base, 0.0, 0.0]
        bnd = ([0.0, lo, 0.0005, 0.0, -np.inf, -np.inf],
               [np.inf, hi, 0.6, np.inf, np.inf, np.inf])
    try:
        popt, pcov = optimize.curve_fit(f, x, y, p0=p0, bounds=bnd, maxfev=200000)
        perr = np.sqrt(np.clip(np.diag(pcov), 0.0, None))
    except Exception as e:  # noqa: BLE001 - record, never swallow silently
        FIT_ERRORS.append(f"{tag}: {type(e).__name__}: {e}")
        res["fit"] = None
        res["converged"] = False
        res["error"] = f"{type(e).__name__}: {e}"
    else:
        A, mu = float(popt[0]), float(popt[1])
        if kind == "voigt":
            sig, gam, sig_err = float(popt[2]), float(popt[3]), float(perr[2])
        else:
            sig, gam, sig_err = float(popt[2]), 0.0, float(perr[2])
        # background-subtracted tail fraction beyond +-3 sigma
        if kind == "voigt":
            core = A * special.voigt_profile(x - mu, sig, max(gam, 1e-6))
        else:
            core = A * np.exp(-0.5 * ((x - mu) / sig) ** 2)
        sig_data = y - (f(x, *popt) - core)
        inside = np.abs(x - mu) <= 3.0 * sig
        ni, no = sig_data[inside].sum(), sig_data[~inside].sum()
        yield_events = A * sig * np.sqrt(2.0 * np.pi) / binw  # peak integral, counts
        res["fit"] = {
            "mu": mu, "mu_err": float(perr[1]),
            "sigma": sig, "sigma_err": sig_err, "gamma": gam,
            "rel_sigma": sig / mu if mu else float("nan"),
            "amplitude": A, "yield_events": float(yield_events),
            "tail_frac_3sig": float(no / ni) if ni > 0 else float("nan"),
            "p0": [float(v) for v in popt],
            "p_err": [float(v) for v in perr],
        }
        # quality verdict: reject slices where the fit ran away
        q = {}
        q["rel_sigma_err_ok"] = bool(sig_err / sig < 0.25) if sig > 0 else False
        q["yield_ok"] = bool(yield_events > 200.0)
        if pdg is not None:
            q["mu_pdg_ok"] = bool(abs(mu - pdg) < max(6.0 * float(perr[1]), 0.004 * pdg))
        q["tail_sane"] = bool(np.isfinite(res["fit"]["tail_frac_3sig"])
                             and -0.6 < res["fit"]["tail_frac_3sig"] < 3.0)
        res["quality"] = q
        res["usable"] = all(q.values()) if pdg is not None else all(
            [q["rel_sigma_err_ok"], q["yield_ok"], q["tail_sane"]])
        ok = (np.isfinite(mu) and np.isfinite(perr[1]) and perr[1] > 0.0
              and np.isfinite(sig) and sig > 0.0 and lo <= mu <= hi)
        res["converged"] = bool(ok)
        if not ok:
            res["error"] = "non-finite or out-of-window parameter"
    res["sideband"] = sideband_width(centers[m], y, spec["sb"])
    return res


def fit_hist(counts, spec, kind, tag, pdg=None):
    """Fit a histogram of a whole mass window; returns a compact result dict."""
    edges = spec["m_edges"]
    centers = 0.5 * (edges[:-1] + edges[1:])
    r = fit_slice(np.asarray(counts, dtype=np.float64), centers, spec,
                  kind=kind, tag=tag, pdg=pdg)
    out = {"n_window": r["n_window"], "converged": r["converged"]}
    if r.get("error"):
        out["error"] = r["error"]
    if r.get("fit"):
        f = r["fit"]
        out.update({"mu": f["mu"], "mu_err": f["mu_err"],
                    "sigma": f["sigma"], "sigma_err": f["sigma_err"],
                    "gamma": f["gamma"], "amplitude": f["amplitude"],
                    "yield_events": f["yield_events"],
                    "tail_frac_3sig": f["tail_frac_3sig"]})
    out["sideband"] = r["sideband"]
    out["bin_width_GeV"] = float(centers[1] - centers[0])
    out["fit_range_GeV"] = list(spec["fit"])
    return out


KIND = {"jpsi": "gauss", "ups1s": "gauss", "z": "voigt"}
PDG = {k: v["mass"] for k, v in RESONANCES.items()}
