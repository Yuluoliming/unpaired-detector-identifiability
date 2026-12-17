# -*- coding: utf-8 -*-
"""Anchor line-shape fits for T8a U4 (D51).

Scope and rules
---------------
* Data are fitted with a binned Poisson likelihood (deviance), never with
  unweighted least squares on bin counts (the legacy model of
  dimuon_anchor/code/measure_anchor.py).
* Simulated samples are weighted; by default they are fitted with a Pearson
  chi2 whose per-bin variance is r * mu_i(theta), where r = sum(w**2)/sum(w)
  over the fitted histogram (T8a-r V4).  The legacy Neyman statistic (variance
  sum(w**2)_i per bin) stays available as statistic="neyman".
* Windows and bin widths follow docs/T4c section 2.1: J/psi 2.60-3.55 GeV,
  psi(2S) 3.50-4.05 GeV, Upsilon 8.5-11.0 GeV, Z 70-110 GeV.
* Z: Voigt profile with the Lorentzian half-width fixed to
  Gamma_Z / 2 = 1.2476 GeV (scipy's voigt_profile gamma is the half-width at
  half maximum), times an exponential background.
* J/psi and psi(2S): Crystal Ball (low-mass tail) times a quadratic background.
  The shape parameters alpha and n are not free in fits that touch data: they
  are fixed globally per resonance from the generator-level fsr_v2 -> B0 ->
  acceptance chain (see docs/T8a_REPORT.md).
* Upsilon: 1S+2S+3S joint fit; the three Crystal Balls share alpha/n, the
  widths scale as sigma_nS = sigma_1S * m_nS / m_1S, the mass differences are
  fixed to PDG, one common mass scale is fitted, the background is quadratic;
  only the Upsilon(1S) result is reported.

All yields are integrals of the signal component over the fit window in units
of events (counts for data, weighted counts for simulation).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
from scipy import optimize, special

__all__ = [
    "MASSES",
    "NATURAL_WIDTH",
    "WINDOWS",
    "FitResult",
    "CrystalBall",
    "VoigtFixedWidth",
    "ExponentialBackground",
    "QuadraticBackground",
    "bin_centers",
    "poisson_deviance",
    "weighted_chi2",
    "histogram_weight_scale",
    "pearson_chi2",
    "fit_poisson_data",
    "fit_weighted_sim",
    "fit_upsilon_joint",
    "fit_free_crystal_ball",
    "fit_region",
    "multi_start",
    "profile_start_upsilon",
    "SIGMA0_STARTS",
    "UPSILON_SIGMA_GRID",
]

# --------------------------------------------------------------------------- #
# constants
# --------------------------------------------------------------------------- #
MASSES = {
    "jpsi": 3.096900,
    "psi2s": 3.686097,
    "ups1s": 9.460300,
    "ups2s": 10.023260,
    "ups3s": 10.355100,
    "z": 91.187600,
}
#: PDG Z width; the Voigt Lorentzian half-width is half of it.
NATURAL_WIDTH = {"z": 2.4952}
#: fit windows and bin widths (T4c section 2.1)
WINDOWS = {
    "jpsi": (2.60, 3.55, 0.0005),
    "psi2s": (3.50, 4.05, 0.0010),
    "ups": (8.50, 11.00, 0.0010),
    "z": (70.0, 110.0, 0.02),
    #: Upsilon(1S)-only window used to extract the shared Crystal Ball alpha, n
    #: (U4.3 shape step); the anchor fits themselves use the joint "ups" window.
    "ups1s": (9.10, 9.86, 0.0010),
}


def bin_centers(lo: float, hi: float, width: float) -> np.ndarray:
    """Bin centers of the half-open [lo, hi) window with the requested width."""
    n = int(round((hi - lo) / width))
    edges = lo + width * np.arange(n + 1)
    return 0.5 * (edges[:-1] + edges[1:])


# --------------------------------------------------------------------------- #
# line shapes (1 at x = mu, so multiplying by A gives the peak height)
# --------------------------------------------------------------------------- #
class CrystalBall:
    """Crystal Ball line shape with a low-mass tail.

    For x above mu - alpha*sigma the shape is Gaussian; below it the power-law
    tail applies.  The value is 1 at x = mu.
    """

    def __init__(self, alpha: float, n: float, mass: float):
        self.alpha = float(alpha)
        self.n = float(n)
        self.mass = float(mass)

    def __call__(self, x, mu, sigma):
        t = (x - mu) / sigma
        a = abs(self.alpha)
        n = self.n
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            gauss = np.exp(-0.5 * t * t)
            denom = n / a - a - t
            denom = np.where(denom > 1e-12, denom, 1e-12)
            tail = (n / a) ** n * np.exp(-0.5 * a * a) / denom ** n
        out = np.where(t > -a, gauss, tail)
        return np.where(np.isfinite(out), out, 0.0)


class VoigtFixedWidth:
    """Voigt profile with fixed Lorentzian half-width, normalised to 1 at mu."""

    def __init__(self, gamma_hwhm: float):
        self.gamma = float(gamma_hwhm)

    def __call__(self, x, mu, sigma):
        core = special.voigt_profile(x - mu, sigma, self.gamma)
        peak = special.voigt_profile(0.0, sigma, self.gamma)
        return core / peak


class ExponentialBackground:
    """b0 * exp(-(x - x0) / L) over the fit window (L > 0)."""

    def __init__(self, x0: float):
        self.x0 = float(x0)

    def __call__(self, x, b0, length):
        length = np.maximum(length, 1e-6)
        return b0 * np.exp(-(x - self.x0) / length)


class QuadraticBackground:
    """b0 + b1 * (x - x0) + b2 * (x - x0)**2."""

    def __init__(self, x0: float):
        self.x0 = float(x0)

    def __call__(self, x, b0, b1, b2):
        d = x - self.x0
        return b0 + b1 * d + b2 * d * d


# --------------------------------------------------------------------------- #
# objective functions
# --------------------------------------------------------------------------- #
def poisson_deviance(counts: np.ndarray, mu: np.ndarray) -> float:
    """Poisson deviance 2 * sum(mu - y + y*ln(y/mu)), empty bins contribute mu."""
    counts = np.asarray(counts, dtype=np.float64)
    mu = np.maximum(np.asarray(mu, dtype=np.float64), 1e-12)
    positive = counts > 0
    out = 2.0 * float(np.sum(mu - counts))
    out += 2.0 * float(np.sum(counts[positive] * np.log(counts[positive] / mu[positive])))
    return out


def weighted_chi2(counts: np.ndarray, sumw2: np.ndarray, mu: np.ndarray) -> float:
    """sum((y - mu)**2 / sumw2) over bins with sumw2 > 0."""
    counts = np.asarray(counts, dtype=np.float64)
    sumw2 = np.asarray(sumw2, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    use = sumw2 > 0.0
    if not np.any(use):
        return float("nan")
    return float(np.sum((counts[use] - mu[use]) ** 2 / sumw2[use]))


def histogram_weight_scale(counts: np.ndarray, sumw2: np.ndarray) -> float:
    """Per-histogram factor r = sum(w**2) / sum(w) of T8a-r V4.

    ``counts`` holds sum(w) per bin and ``sumw2`` holds sum(w**2) per bin;
    the ratio is a single constant per histogram.  Only bins populated by the
    weighted sample (sumw2 > 0) enter the sums.
    """
    counts = np.asarray(counts, dtype=np.float64)
    sumw2 = np.asarray(sumw2, dtype=np.float64)
    use = sumw2 > 0.0
    if not np.any(use):
        return float("nan")
    denom = float(np.sum(counts[use]))
    if not np.isfinite(denom) or denom <= 0.0:
        return float("nan")
    return float(np.sum(sumw2[use]) / denom)


def pearson_chi2(counts: np.ndarray, model: np.ndarray, scale: float,
                 *, sumw2: np.ndarray | None = None) -> float:
    """Pearson chi2 for a weighted histogram (T8a-r V4).

    Per-bin variance is ``scale * mu_i(theta)`` with ``scale`` the histogram
    factor r = sum(w**2)/sum(w), instead of the observed sum(w**2)_i.  Bins
    with sumw2 == 0 carry no sample entries and are dropped.  Where the model
    is not positive the variance is floored at a tiny fraction of the largest
    model value, so negative predictions are penalised instead of silently
    dropping out of the sum.
    """
    counts = np.asarray(counts, dtype=np.float64)
    mu = np.asarray(model, dtype=np.float64)
    use = np.ones(mu.shape, dtype=bool)
    if sumw2 is not None:
        use = np.asarray(sumw2, dtype=np.float64) > 0.0
    if not np.any(use) or not np.isfinite(scale) or scale <= 0.0:
        return float("nan")
    m = mu[use]
    y = counts[use]
    floor = 1e-6 * float(np.max(np.abs(m)))
    var = float(scale) * np.maximum(m, floor)
    return float(np.sum((y - m) ** 2 / var))


def _weighted_objective(ys, vs, model, statistic):
    """Objective for a weighted histogram histogram under ``statistic``.

    Returns ``(objective, weight_scale, kind)``; ``weight_scale`` is the
    histogram factor r of the Pearson statistic (NaN for the Neyman one).
    """
    if statistic == "pearson":
        scale = histogram_weight_scale(ys, vs)

        def objective(p):
            return pearson_chi2(ys, model(p), scale, sumw2=vs)

        return objective, float(scale), "pearson_chi2"
    if statistic == "neyman":

        def objective(p):
            return weighted_chi2(ys, vs, model(p))

        return objective, float("nan"), "weighted_chi2"
    raise ValueError("unknown statistic %r (expected 'pearson' or 'neyman')"
                     % (statistic,))


@dataclass
class FitResult:
    """Container for one fit (data or simulation side)."""

    kind: str
    names: tuple
    params: np.ndarray
    errors: np.ndarray
    nll: float
    chi2: float
    ndf: int
    converged: bool
    at_bound: dict
    yields: dict
    objective: float = float("nan")
    extra: dict = field(default_factory=dict)

    @property
    def chi2_ndf(self) -> float:
        return float(self.chi2 / self.ndf) if self.ndf > 0 else float("nan")

    def as_dict(self) -> dict:
        out = {
            "kind": self.kind,
            "params": {k: float(v) for k, v in zip(self.names, self.params)},
            "errors": {k: float(v) for k, v in zip(self.names, self.errors)},
            "nll": float(self.nll),
            "chi2": float(self.chi2),
            "ndf": int(self.ndf),
            "chi2_ndf": self.chi2_ndf,
            "objective": float(self.objective),
            "converged": bool(self.converged),
            "at_bound": {str(k): bool(v) for k, v in self.at_bound.items()},
            "yields": {str(k): float(v) for k, v in self.yields.items()},
        }
        extra = {}
        for k, v in self.extra.items():
            if isinstance(v, (int, float, np.floating, np.integer)):
                extra[k] = float(v)
            else:
                extra[k] = v
        out["extra"] = extra
        return out


def _hessian_errors(func: Callable[[np.ndarray], float], p: np.ndarray,
                    step_scale: float = 1e-4) -> np.ndarray:
    """Finite-difference inverse-Hessian errors of func at p (nan on failure)."""
    p = np.asarray(p, dtype=np.float64)
    n = p.size
    f0 = float(func(p))
    h = np.maximum(np.abs(p) * step_scale, 1e-8)
    hess = np.zeros((n, n))
    for i in range(n):
        ei = np.zeros(n)
        ei[i] = h[i]
        hess[i, i] = (func(p + ei) - 2.0 * f0 + func(p - ei)) / (h[i] * h[i])
        for j in range(i + 1, n):
            ej = np.zeros(n)
            ej[j] = h[j]
            fpp = func(p + ei + ej)
            fpm = func(p + ei - ej)
            fmp = func(p - ei + ej)
            fmm = func(p - ei - ej)
            hess[i, j] = hess[j, i] = (fpp - fpm - fmp + fmm) / (4.0 * h[i] * h[j])
    try:
        cov = np.linalg.inv(hess)
        diag = np.diag(cov)
        if np.any(diag < 0.0) or not np.all(np.isfinite(diag)):
            raise np.linalg.LinAlgError("non-positive covariance")
        return np.sqrt(diag)
    except (np.linalg.LinAlgError, ValueError):
        return np.full(n, np.nan)


def _bound_flags(p: np.ndarray, bounds: Sequence[tuple], tol: float = 1e-3) -> dict:
    flags = {}
    for i, (lo, hi) in enumerate(bounds):
        v = float(p[i])
        if np.isfinite(lo) and abs(v - lo) <= tol * max(1.0, abs(lo)):
            flags["p%d_at_lower" % i] = True
        if np.isfinite(hi) and abs(v - hi) <= tol * max(1.0, abs(hi)):
            flags["p%d_at_upper" % i] = True
    return flags


def _minimise(objective, p0, bounds, maxiter):
    return optimize.minimize(objective, np.asarray(p0, dtype=np.float64),
                             method="L-BFGS-B", bounds=bounds,
                             options={"maxiter": int(maxiter),
                                      "maxfun": 4 * int(maxiter)})


def _initial_peak(x: np.ndarray, y: np.ndarray):
    """Amplitude, peak position and background level guesses from the histogram."""
    if y.size < 3:
        return 1.0, float(x[0]), 0.0
    order = np.argsort(y)
    k = max(1, y.size // 6)
    base = float(np.median(y[order[:k]]))
    return float(max(y.max() - base, 1.0)), float(x[int(np.argmax(y))]), base


def _make_shape(kind: str, tag: str, alpha, n, x0: float):
    if kind == "cb":
        if alpha is None or n is None:
            raise ValueError("%s: Crystal Ball fits need fixed alpha and n" % tag)
        return CrystalBall(alpha, n, MASSES.get(tag, x0))
    if kind == "voigt":
        return VoigtFixedWidth(0.5 * NATURAL_WIDTH["z"])
    raise ValueError("unknown fit kind %r" % (kind,))


def _make_bkg(background: str, x0: float):
    if background == "quadratic":
        return QuadraticBackground(x0), 3
    if background == "exponential":
        return ExponentialBackground(x0), 2
    raise ValueError("unknown background %r" % (background,))


def _yield_of_signal(amp: float, shape, x: np.ndarray, mu: float, sigma: float,
                     width: float) -> float:
    return float(amp * np.sum(shape(x, mu, sigma)) * width)


def _window_mask(x, lo, hi):
    return (x >= lo) & (x <= hi)


# --------------------------------------------------------------------------- #
# single-resonance fits
# --------------------------------------------------------------------------- #
def fit_poisson_data(counts, region, *, alpha=None, n=None, background="quadratic",
                     fit_range=None, sigma_bounds=(0.0005, 40.0), maxiter=20000,
                     sigma0=0.02, tag=None) -> FitResult:
    """Fit binned data counts in the region window with a Poisson likelihood."""
    lo, hi, width = WINDOWS[region]
    counts = np.asarray(counts, dtype=np.float64)
    x = bin_centers(lo, hi, width)
    if counts.size != x.size:
        raise ValueError("%s: counts size %d != n bins %d"
                         % (region, counts.size, x.size))
    f_lo, f_hi = fit_range if fit_range else (lo, hi)
    use = _window_mask(x, f_lo, f_hi)
    xs, ys = x[use], counts[use]
    kind = "voigt" if region == "z" else "cb"
    x0 = float(np.mean(xs))
    shape = _make_shape(kind, region, alpha, n, x0)
    bkg, n_bkg = _make_bkg(background, x0)
    A0, mu0, base = _initial_peak(xs, ys)
    if background == "exponential":
        p0 = [A0, mu0, float(sigma0), base, 10.0]
        lo_b = [0.0, f_lo, sigma_bounds[0], 0.0, 0.1]
        hi_b = [np.inf, f_hi, sigma_bounds[1], np.inf, 10.0 * (f_hi - f_lo)]
    else:
        p0 = [A0, mu0, float(sigma0), base, 0.0, 0.0]
        lo_b = [0.0, f_lo, sigma_bounds[0], 0.0, -np.inf, -np.inf]
        hi_b = [np.inf, f_hi, sigma_bounds[1], np.inf, np.inf, np.inf]
    bounds = list(zip(lo_b, hi_b))

    def model(p):
        return p[0] * shape(xs, p[1], p[2]) + bkg(xs, *p[3:])

    def objective(p):
        return poisson_deviance(ys, np.maximum(model(p), 1e-12))

    names = ["A", "mu", "sigma"] + ["b%d" % i for i in range(n_bkg)]
    res = _minimise(objective, p0, bounds, maxiter)
    p = np.asarray(res.x, dtype=np.float64)
    mu_model = np.maximum(model(p), 1e-12)
    chi2 = float(np.sum((ys - mu_model) ** 2 / mu_model))
    return FitResult(
        kind="poisson_data", names=tuple(names), params=p,
        errors=_hessian_errors(objective, p), nll=poisson_deviance(ys, mu_model),
        chi2=chi2, ndf=int(ys.size - p.size), converged=bool(res.success),
        at_bound=_bound_flags(p, bounds), objective=float(res.fun),
        yields={"signal": _yield_of_signal(p[0], shape, xs, p[1], p[2], width)},
        extra={"region": region, "window": [float(f_lo), float(f_hi)],
               "width": float(width), "n_bins": int(xs.size),
               "alpha": alpha, "n_shape": n, "background": background,
               "objective": "poisson_deviance", "message": str(res.message),
               "tag": tag or region},
    )


def fit_weighted_sim(counts, sumw2, region, *, alpha=None, n=None,
                     background="quadratic", fit_range=None,
                     sigma_bounds=(0.0005, 40.0), maxiter=20000,
                     sigma0=0.02, tag=None,
                     statistic="pearson") -> FitResult:
    """Fit a weighted simulation histogram.

    ``statistic="pearson"`` (default, T8a-r V4) uses the model prediction for
    the per-bin variance, r * mu_i(theta); ``statistic="neyman"`` keeps the
    legacy observed sum(w**2)_i variance.
    """
    lo, hi, width = WINDOWS[region]
    counts = np.asarray(counts, dtype=np.float64)
    sumw2 = np.asarray(sumw2, dtype=np.float64)
    x = bin_centers(lo, hi, width)
    if counts.size != x.size or sumw2.size != x.size:
        raise ValueError("%s: histogram size mismatch" % region)
    f_lo, f_hi = fit_range if fit_range else (lo, hi)
    use = _window_mask(x, f_lo, f_hi)
    xs, ys, vs = x[use], counts[use], sumw2[use]
    kind = "voigt" if region == "z" else "cb"
    x0 = float(np.mean(xs))
    shape = _make_shape(kind, region, alpha, n, x0)
    bkg, n_bkg = _make_bkg(background, x0)
    A0, mu0, base = _initial_peak(xs, ys)
    if background == "exponential":
        p0 = [A0, mu0, float(sigma0), base, 10.0]
        lo_b = [0.0, f_lo, sigma_bounds[0], 0.0, 0.1]
        hi_b = [np.inf, f_hi, sigma_bounds[1], np.inf, 10.0 * (f_hi - f_lo)]
    else:
        p0 = [A0, mu0, float(sigma0), base, 0.0, 0.0]
        lo_b = [0.0, f_lo, sigma_bounds[0], 0.0, -np.inf, -np.inf]
        hi_b = [np.inf, f_hi, sigma_bounds[1], np.inf, np.inf, np.inf]
    bounds = list(zip(lo_b, hi_b))

    def model(p):
        return p[0] * shape(xs, p[1], p[2]) + bkg(xs, *p[3:])

    objective, weight_scale, objective_kind = _weighted_objective(
        ys, vs, model, statistic)

    names = ["A", "mu", "sigma"] + ["b%d" % i for i in range(n_bkg)]
    res = _minimise(objective, p0, bounds, maxiter)
    p = np.asarray(res.x, dtype=np.float64)
    chi2 = float(objective(p))
    return FitResult(
        kind="weighted_sim", names=tuple(names), params=p,
        errors=_hessian_errors(objective, p), nll=chi2, chi2=chi2,
        ndf=int(np.count_nonzero(vs > 0) - p.size), converged=bool(res.success),
        at_bound=_bound_flags(p, bounds), objective=float(res.fun),
        yields={"signal": _yield_of_signal(p[0], shape, xs, p[1], p[2], width)},
        extra={"region": region, "window": [float(f_lo), float(f_hi)],
               "width": float(width), "n_bins": int(xs.size),
               "alpha": alpha, "n_shape": n, "background": background,
               "objective": objective_kind, "statistic": statistic,
               "weight_scale": float(weight_scale),
               "message": str(res.message), "tag": tag or region},
    )


def fit_upsilon_joint(counts, *, alpha, n, sumw2=None, fit_range=None,
                      sigma_bounds=(0.0005, 2.0), mass_ratio_fixed=True,
                      maxiter=30000, sigma0=0.05, p0=None, tag="ups",
                      statistic="pearson") -> FitResult:
    """Joint 1S+2S+3S Crystal Ball fit with shared alpha/n and PDG spacing.

    Parameters: [A_1S, A_2S, A_3S, mu_1S, sigma_1S, b0, b1, b2].
    sigma_nS = sigma_1S * m_nS / m_1S and mu_nS = mu_1S + (m_nS - m_1S)_PDG.
    """
    lo, hi, width = WINDOWS["ups"]
    counts = np.asarray(counts, dtype=np.float64)
    x = bin_centers(lo, hi, width)
    if counts.size != x.size:
        raise ValueError("%s: counts size %d != n bins %d"
                         % (tag, counts.size, x.size))
    f_lo, f_hi = fit_range if fit_range else (lo, hi)
    use = _window_mask(x, f_lo, f_hi)
    xs, ys = x[use], counts[use]
    vs = None
    if sumw2 is not None:
        vs = np.asarray(sumw2, dtype=np.float64)[use]
    x0 = float(np.mean(xs))
    m1, m2, m3 = MASSES["ups1s"], MASSES["ups2s"], MASSES["ups3s"]
    shift = (0.0, m2 - m1, m3 - m1)
    ratio = (1.0,
             (m2 / m1) if mass_ratio_fixed else 1.0,
             (m3 / m1) if mass_ratio_fixed else 1.0)
    cbs = [CrystalBall(alpha, n, m) for m in (m1, m2, m3)]
    bkg = QuadraticBackground(x0)

    def model(p):
        out = bkg(xs, p[5], p[6], p[7])
        for k, cb in enumerate(cbs):
            out = out + p[k] * cb(xs, p[3] + shift[k], p[4] * ratio[k])
        return out

    A0, mu0, base = _initial_peak(xs, ys)
    lo_b = [0.0, 0.0, 0.0, f_lo, sigma_bounds[0], 0.0, -np.inf, -np.inf]
    hi_b = [np.inf, np.inf, np.inf, f_hi, sigma_bounds[1], np.inf, np.inf, np.inf]
    bounds = list(zip(lo_b, hi_b))
    names = ["A_1S", "A_2S", "A_3S", "mu_1S", "sigma_1S", "b0", "b1", "b2"]
    if p0 is None:
        p0 = [A0 / 2.0, A0 / 8.0, A0 / 16.0, mu0, float(sigma0), base, 0.0, 0.0]
    else:
        p0 = [float(v) for v in p0]

    weight_scale = float("nan")
    if vs is None:
        def objective(p):
            return poisson_deviance(ys, np.maximum(model(p), 1e-12))
        objective_kind = "poisson_deviance"
    else:
        objective, weight_scale, objective_kind = _weighted_objective(
            ys, vs, model, statistic)

    res = _minimise(objective, p0, bounds, maxiter)
    p = np.asarray(res.x, dtype=np.float64)
    mu_model = model(p)
    mu_pos = np.maximum(mu_model, 1e-12)
    if vs is None:
        chi2 = float(np.sum((ys - mu_pos) ** 2 / mu_pos))
        ndf = int(ys.size - p.size)
    else:
        chi2 = float(objective(p))
        ndf = int(np.count_nonzero(vs > 0) - p.size)
    yields = {}
    for k, (label, cb, r, s) in enumerate(zip(("1S", "2S", "3S"), cbs, ratio, shift)):
        yields[label] = _yield_of_signal(p[k], cb, xs, p[3] + s, p[4] * r, width)
    return FitResult(
        kind="ups_joint", names=tuple(names), params=p,
        errors=_hessian_errors(objective, p), nll=poisson_deviance(ys, mu_pos),
        chi2=chi2, ndf=ndf, converged=bool(res.success),
        at_bound=_bound_flags(p, bounds), yields=yields, objective=float(res.fun),
        extra={"window": [float(f_lo), float(f_hi)], "width": float(width),
               "n_bins": int(xs.size), "alpha": alpha, "n_shape": n,
               "objective": objective_kind, "statistic": statistic,
               "weight_scale": float(weight_scale), "message": str(res.message),
               "mass_shifts": [float(s) for s in shift],
               "mass_ratios": [float(r) for r in ratio],
               "mass_ratio_fixed": bool(mass_ratio_fixed), "tag": tag},
    )



def fit_free_crystal_ball(counts, region, *, sumw2=None, fit_range=None,
                          sigma_bounds=(0.05, 5.0), alpha_bounds=(0.3, 5.0),
                          n_bounds=(1.0, 60.0), background="quadratic",
                          maxiter=40000, sigma0=0.05, tag=None,
                          statistic="pearson") -> FitResult:
    """Fit a Crystal Ball with FREE alpha and n (used only to fix the global
    shape parameters from simulation; data fits keep alpha/n fixed).

    Parameter layout: [A, mu, sigma, alpha, n, b0, b1, b2].
    """
    lo, hi, width = WINDOWS[region]
    counts = np.asarray(counts, dtype=np.float64)
    x = bin_centers(lo, hi, width)
    if counts.size != x.size:
        raise ValueError("%s: counts size %d != n bins %d"
                         % (tag or region, counts.size, x.size))
    f_lo, f_hi = fit_range if fit_range else (lo, hi)
    use = _window_mask(x, f_lo, f_hi)
    xs, ys = x[use], counts[use]
    vs = None if sumw2 is None else np.asarray(sumw2, dtype=np.float64)[use]
    x0 = float(np.mean(xs))
    bkg = QuadraticBackground(x0)

    def shape_free(xx, mu, sigma, alpha, n):
        return CrystalBall(alpha, n, MASSES[region])(xx, mu, sigma)

    def model(p):
        return (p[0] * shape_free(xs, p[1], p[2], p[3], p[4])
                + bkg(xs, p[5], p[6], p[7]))

    A0, mu0, base = _initial_peak(xs, ys)
    p0 = [A0, mu0, float(sigma0), 1.5, 5.0, base, 0.0, 0.0]
    lo_b = [0.0, f_lo, sigma_bounds[0], alpha_bounds[0], n_bounds[0], 0.0, -np.inf, -np.inf]
    hi_b = [np.inf, f_hi, sigma_bounds[1], alpha_bounds[1], n_bounds[1], np.inf, np.inf, np.inf]
    bounds = list(zip(lo_b, hi_b))
    names = ["A", "mu", "sigma", "alpha", "n", "b0", "b1", "b2"]

    weight_scale = float("nan")
    if vs is None:
        def objective(p):
            return poisson_deviance(ys, np.maximum(model(p), 1e-12))
        kind = "free_cb_poisson"
        objective_kind = "poisson_deviance"
    else:
        objective, weight_scale, objective_kind = _weighted_objective(
            ys, vs, model, statistic)
        kind = "free_cb_weighted"

    res = _minimise(objective, p0, bounds, maxiter)
    p = np.asarray(res.x, dtype=np.float64)
    mu_model = np.maximum(model(p), 1e-12)
    if vs is None:
        chi2 = float(np.sum((ys - mu_model) ** 2 / mu_model))
        ndf = int(ys.size - p.size)
    else:
        chi2 = float(objective(p))
        ndf = int(np.count_nonzero(vs > 0) - p.size)
    sig = p[0] * CrystalBall(p[3], p[4], MASSES[region])(xs, p[1], p[2])
    return FitResult(
        kind=kind, names=tuple(names), params=p,
        errors=_hessian_errors(objective, p), nll=poisson_deviance(ys, mu_model),
        chi2=chi2, ndf=ndf, converged=bool(res.success),
        at_bound=_bound_flags(p, bounds), objective=float(res.fun),
        yields={"signal": float(np.sum(sig) * width)},
        extra={"region": region, "window": [float(f_lo), float(f_hi)],
               "width": float(width), "n_bins": int(xs.size),
               "background": background, "objective": objective_kind,
               "statistic": statistic, "weight_scale": float(weight_scale),
               "message": str(res.message), "tag": tag or region},
    )


# --------------------------------------------------------------------------- #
# multi-start helper (optimiser robustness; the fit model is unchanged)
# --------------------------------------------------------------------------- #
SIGMA0_STARTS = (0.02, 0.05, 0.10, 0.20)


def multi_start(fit, *args, sigma0s=SIGMA0_STARTS, **kwargs) -> FitResult:
    """Run a shape fit from several ``sigma0`` starts and keep the best.

    The likelihood/chi2 model is untouched: only the optimiser starting point
    for the width changes.  L-BFGS-B can stall at the sigma lower bound from
    the default start on weighted histograms with a wide weight dynamic range,
    even when the global minimum is at a physical width.
    """
    best = None
    best_s0 = float("nan")
    for s0 in sigma0s:
        r = fit(*args, sigma0=float(s0), **kwargs)
        if best is None or (np.isfinite(r.objective) and r.objective < best.objective):
            best, best_s0 = r, float(s0)
    if best is None:
        raise ValueError("multi_start: empty sigma0 list")
    best.extra["sigma0_starts"] = [float(s) for s in sigma0s]
    best.extra["sigma0_best"] = best_s0
    return best


# Fixed-sigma scan nodes used to seed the joint Upsilon fit.  The joint fit has
# a spurious sigma -> 0 basin on weighted histograms whose variance is dominated
# by a few small-error bins; starting the free fit from a grid node inside the
# physical basin escapes it, while starting from a fixed list of widths does not.
UPSILON_SIGMA_GRID = tuple(round(0.01 * i, 4) for i in range(1, 31))


def profile_start_upsilon(counts, *, alpha, n, sumw2=None, fit_range=None,
                          sigma_grid=UPSILON_SIGMA_GRID, n_refine=3,
                          sigma_bounds=(0.0005, 2.0), mass_ratio_fixed=True,
                          maxiter=30000, tag="ups") -> FitResult:
    """Joint Upsilon fit seeded by a fixed-sigma profile scan of the objective.

    The estimator is unchanged: the same weighted chi2 (or Poisson deviance) is
    minimised by the same L-BFGS-B.  Only the starting point is chosen by first
    profiling the objective over a coarse grid of widths held fixed, then
    releasing the width from the best few grid nodes.
    """
    trials = []
    for s in sigma_grid:
        try:
            r = fit_upsilon_joint(counts, alpha=alpha, n=n, sumw2=sumw2,
                                  fit_range=fit_range, sigma_bounds=(float(s), float(s)),
                                  mass_ratio_fixed=mass_ratio_fixed,
                                  maxiter=maxiter, tag=tag)
        except (ValueError, RuntimeError, FloatingPointError):
            continue
        if np.isfinite(r.objective):
            trials.append((float(r.objective), float(s), np.array(r.params, dtype=float)))
    if not trials:
        raise RuntimeError("profile_start_upsilon: no finite fixed-sigma trial")
    trials.sort(key=lambda t: t[0])
    seeds = trials[: max(1, int(n_refine))]
    best = None
    for _obj, s, p0 in seeds:
        r = fit_upsilon_joint(counts, alpha=alpha, n=n, sumw2=sumw2,
                              fit_range=fit_range, sigma_bounds=sigma_bounds,
                              mass_ratio_fixed=mass_ratio_fixed, maxiter=maxiter,
                              tag=tag, p0=p0, sigma0=s)
        if best is None or (np.isfinite(r.objective) and r.objective < best.objective):
            best = r
    if best is None:
        raise RuntimeError("profile_start_upsilon: refinement failed")
    best.extra["sigma_profile_grid"] = [float(s) for s in sigma_grid]
    best.extra["sigma_profile_scan_best"] = float(trials[0][1])
    best.extra["sigma_profile_scan_objective"] = float(trials[0][0])
    best.extra["sigma_profile_refine_seeds"] = [float(t[1]) for t in seeds]
    return best

def fit_region(counts, region, *, sumw2=None, alpha=None, n=None,
               background="quadratic", fit_range=None, tag=None,
               statistic="pearson") -> FitResult:
    """Dispatch: region 'ups' uses fit_upsilon_joint, others the single fits."""
    if region == "ups":
        return fit_upsilon_joint(counts, alpha=alpha, n=n, sumw2=sumw2,
                                 fit_range=fit_range, tag=tag or "ups",
                                 statistic=statistic)
    if sumw2 is None:
        return fit_poisson_data(counts, region, alpha=alpha, n=n,
                                background=background, fit_range=fit_range, tag=tag)
    return fit_weighted_sim(counts, sumw2, region, alpha=alpha, n=n,
                            background=background, fit_range=fit_range, tag=tag,
                            statistic=statistic)