# -*- coding: utf-8 -*-
"""T4c K5/K6 shared helpers.

Reuses the T4b G4 measurement recipe unchanged:
  smear (otus_fastsim.api.sample, stub cut B, seed 20261106)
  -> acceptance on RECONSTRUCTED muons (both |eta|<2.4, both pt>3.5)
  -> bin RECO abseta=0.5(|eta1|+|eta2|), apt=0.5(pt1+pt2)
  -> weighted histogram (K6) / counts (K5 unbiased side, weight=1)
  -> model A (t4_anchorfit.fit_hist, Gaussian + quadratic bg, unweighted LS, pcov)
     model B (Gaussian + linear bg, unweighted LS, pcov)

K6 difference vs G4 (only difference, per taskbook):
  * histogram is WEIGHTED: h = sum(w); bin statistical error sqrt(sum w^2)
  * fit itself stays UNWEIGHTED least squares on that weighted histogram
    (same as G4: no bin errors enter the fit); pcov errors are scale invariant
    under a global rescaling of the weights, so the weight normalisation does
    not matter for mu/sigma/err.
  * fit gate on n_eff = (sum w)^2 / sum w^2 >= 200 (G4 used n_window >= 200);
    200 <= n_eff < 2000 is flagged low_statistics; sum(w) < 500 uses the G4
    low-statistics fit copies (G4 switched at n_window < 500).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys

import numpy as np
from scipy import optimize

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import t4b_g4_common as C          # noqa: E402  (T4b shared helpers, read-only import)
import t4_anchorfit as af          # noqa: E402  (model A core, read-only import)

DESKTOP = os.path.dirname(ROOT)
ANCHOR_ROOT = os.path.join(DESKTOP, "dimuon_anchor")
ZPRIOR = os.path.join(r"D:\otus_program_data\dimuon_anchor\zpriors", "dimuon_zprior.npz")
UPS1S_V1 = os.path.join(ROOT, "work", "priors", "ups1s_v1.npz")
FSR_DIR = os.path.join(ROOT, "work", "priors", "fsr_v1")
BIAS_DIR = os.path.join(ROOT, "work", "priors", "biased_v1")
BIAS_SUFFIX = ""               # "" = final, "_interim" / "_smoke" = unfinished merges
WORK = os.path.join(ROOT, "work", "t4c_k56_work")
FIG_DIR = os.path.join(ROOT, "verify", "T4c", "figs")
K5_JSON = os.path.join(ROOT, "verify", "T4c", "K5_crosscheck.json")
K6_JSON = os.path.join(ROOT, "verify", "T4c", "K6_fsr_impact_per_cell.json")
LEAD_ANCHOR_ERRORS = os.path.join(ROOT, "verify", "T4b", "lead_anchor_errors.json")
G4_JSON = os.path.join(ROOT, "verify", "T4b", "G4_fsr_anchor_impact.json")
GRID_JSON = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results", "tables", "anchors_jpsi_v1.csv")
MODEL_ONNX = os.path.join(ROOT, "repo", "artifacts", "stub_gauss_io_v1.onnx")

SEED = C.DEFAULT_SEED
ROLES = ("modelA", "modelB")
SIDES = ("noFSR", "FSR")
MODEL_LETTER = {"modelA": "A", "modelB": "B"}

# T4b reference (unbiased) priors -- read-only
REF_STATES = {
    "jpsi": dict(label="J/psi", noFSR=[ZPRIOR],
                 FSR=[os.path.join(FSR_DIR, "jpsi_fsr_v1.npz")],
                 region=C.REGIONS["jpsi"]),
    "psi2s": dict(label="psi(2S)", noFSR=[ZPRIOR],
                  FSR=[os.path.join(FSR_DIR, "psi2s_fsr_v1.npz")],
                  region=C.REGIONS["psi2s"]),
    "ups1s": dict(label="Upsilon(1S)", noFSR=[ZPRIOR, UPS1S_V1],
                  FSR=[os.path.join(FSR_DIR, "ups1s_fsr_v1.npz")],
                  region=C.REGIONS["ups1s"]),
}
def bias_stem(state, subset):
    """File stem for a K4 merge product (respects the interim/final suffix)."""
    return "%s_%s_biased_v1%s" % (state, subset, BIAS_SUFFIX)


def set_bias_suffix(suffix=""):
    """Select the K4 merge products: final (""), interim ("_interim"), smoke ("_smoke")."""
    global BIAS_SUFFIX
    BIAS_SUFFIX = suffix or ""
    for st in BIAS_STATES:
        BIAS_STATES[st]["noFSR"] = [os.path.join(BIAS_DIR, bias_stem(st, "nofsr") + ".npz")]
        BIAS_STATES[st]["FSR"] = [os.path.join(BIAS_DIR, bias_stem(st, "fsr") + ".npz")]


# T4c K4 biased priors -- Lead owns this directory; this code only reads it.
BIAS_STATES = {
    st: dict(label=REF_STATES[st]["label"],
             noFSR=[os.path.join(BIAS_DIR, "%s_nofsr_biased_v1.npz" % st)],
             FSR=[os.path.join(BIAS_DIR, "%s_fsr_biased_v1.npz" % st)],
             region=REF_STATES[st]["region"])
    for st in ("jpsi", "psi2s", "ups1s")
}

ACCEPT_DEF = ("both muons |eta_reco| < 2.4 AND both muons pt_reco > 3.5 GeV "
              "(RECONSTRUCTED, order: smear -> acceptance -> bin)")
PIPELINE_ORDER = ("smear (otus_fastsim.api.sample, stub cut B, seed 20261106) -> "
                  "acceptance(pt_reco>3.5, |eta_reco|<2.4 both muons) -> "
                  "bin(reco abseta=0.5(|eta1|+|eta2|), apt=0.5(pt1+pt2)) -> "
                  "weighted histogram -> fit")
N_EFF_MIN = 200.0
N_EFF_LOWSTAT_MAX = 2000.0
FIT_LOWSTAT_SUMW = 500.0       # G4's n_window<500 switch, in sum(w) units
FIT_SIGMA_FLOOR = 0.0006       # sigma at/near the 0.0005 fit lower bound -> degenerate
FIT_SIGMA_CEIL = 0.59          # sigma at/near the 0.6 fit upper bound -> degenerate
FIT_MU_EDGE_MARGIN = 0.002     # mu within this of a fit-window edge -> degenerate
FIT_SIGMA68_RATIO_MIN = 0.2    # fit sigma / weighted sigma68 below this -> degenerate
FIT_SIGMA68_RATIO_MAX = 5.0    # fit sigma / weighted sigma68 above this -> degenerate


# --------------------------------------------------------------------------- #
# small utilities
# --------------------------------------------------------------------------- #
def ensure_dirs():
    for d in (WORK, FIG_DIR):
        os.makedirs(d, exist_ok=True)


def sha256_file(path):
    return C.sha256_file(path)


def file_record(path, role, rows=None):
    return C.file_record(path, role, rows)


def utcnow_iso():
    return C.utcnow_iso()


def json_clean(obj):
    return C.json_clean(obj)


def write_json(path, obj):
    ensure_dirs()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(json_clean(obj), f, indent=2, allow_nan=False)
    return path


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
# prior loading (adds the K4 weight column)
# --------------------------------------------------------------------------- #
def load_prior(path, state, with_weight=False, need_weight=False):
    """Load one prior npz (T4b layout) plus, optionally, the K4 'weight' column.

    weight keys: '<state>__weight' first, then bare 'weight'.  No row is dropped
    here; the K4 storage filter is already baked into the biased products.
    """
    path = os.path.abspath(path)
    p = C.load_npz_prior(path, state)
    if with_weight:
        w = None
        with np.load(path, allow_pickle=False) as d:
            files = set(d.files)
            for k in (state + "__weight", "weight"):
                if k in files:
                    w = np.asarray(d[k], dtype=np.float64)
                    break
        if w is None:
            if need_weight:
                raise KeyError("%s: no '%s__weight' / 'weight' column" % (path, state))
            w = np.ones(p["n"], dtype=np.float64)
        if w.size != p["n"]:
            raise ValueError("%s: weight has %d rows, expected %d" % (path, w.size, p["n"]))
        if not np.all(np.isfinite(w)):
            raise ValueError("%s: non-finite weights" % path)
        if np.any(w < 0):
            raise ValueError("%s: negative weights" % path)
        p["weight"] = w
    return p


def load_priors(paths, state, with_weight=False, need_weight=False):
    parts = [load_prior(x, state, with_weight, need_weight) for x in paths]
    if len(parts) == 1:
        return parts[0]
    out = C.concat_priors(parts)
    if with_weight:
        out["weight"] = np.concatenate([x["weight"] for x in parts])
    return out


def weight_summary(w):
    w = np.asarray(w, dtype=np.float64)
    sw = float(w.sum())
    sw2 = float((w * w).sum())
    return {
        "n": int(w.size), "sum_w": sw, "sum_w2": sw2,
        "n_eff": float(sw * sw / sw2) if sw2 > 0 else 0.0,
        "w_min": float(w.min()) if w.size else None,
        "w_median": float(np.median(w)) if w.size else None,
        "w_max": float(w.max()) if w.size else None,
        "w_q01": float(np.quantile(w, 0.01)) if w.size else None,
        "w_q99": float(np.quantile(w, 0.99)) if w.size else None,
    }


# --------------------------------------------------------------------------- #
# weighted histogram: same bin assignment as C.histogram_1d
# --------------------------------------------------------------------------- #
def hist_w(values, weights, spec):
    edges = spec["m_edges"]
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if v.size != w.size:
        raise ValueError("hist_w: %d values vs %d weights" % (v.size, w.size))
    nb = len(edges) - 1
    im = np.searchsorted(edges, v, side="right") - 1
    ok = (im >= 0) & (im < nb)
    h = np.bincount(im[ok], weights=w[ok], minlength=nb).astype(np.float64)
    sw2 = np.bincount(im[ok], weights=w[ok] * w[ok], minlength=nb).astype(np.float64)
    return h, sw2


def window_stats(h, sw2, spec):
    c = C.bin_centers(spec)
    lo, hi = spec["fit"]
    sel = (c >= lo) & (c <= hi)
    sw = float(h[sel].sum())
    sw2w = float(sw2[sel].sum())
    return {"sum_w": sw, "sum_w2": sw2w,
            "n_eff": float(sw * sw / sw2w) if sw2w > 0 else 0.0}


def window_counts(h, spec):
    c = C.bin_centers(spec)
    lo, hi = spec["fit"]
    return float(h[(c >= lo) & (c <= hi)].sum())


# --------------------------------------------------------------------------- #
# fits (unweighted LS on the weighted histogram, exactly G4's fit core)
# --------------------------------------------------------------------------- #
def _fit_anchor_lowstat(counts, spec, tag=""):
    centers = C.bin_centers(spec)
    lo, hi = spec["fit"]
    m = (centers >= lo) & (centers <= hi)
    x = centers[m]
    y = np.asarray(counts, dtype=np.float64)[m]
    nw = float(y.sum())
    if x.size < 6:
        return {"n_window": float(nw), "converged": False,
                "error": "too few bins in fit window"}
    x0 = float(x.mean())
    f = af.gauss_model(x0, "gauss")
    base = float(np.median(np.sort(y)[:max(3, len(y) // 6)]))
    peak = float(max(y.max() - base, 1.0))
    width_guess = max(0.005, 0.02 * (hi - lo) / 2.0)
    p0 = [peak, float(x[int(np.argmax(y))]), width_guess, base, 0.0, 0.0]
    bounds = ([0.0, lo, 0.0005, 0.0, -np.inf, -np.inf],
              [np.inf, hi, 0.6, np.inf, np.inf, np.inf])
    try:
        popt, pcov = optimize.curve_fit(f, x, y, p0=p0, bounds=bounds, maxfev=200000)
        perr = np.sqrt(np.clip(np.diag(pcov), 0.0, None))
    except Exception as exc:  # noqa: BLE001 - report the literal failure
        return {"n_window": float(nw), "converged": False,
                "error": "%s: %s" % (type(exc).__name__, exc)}
    mu, sig = float(popt[1]), float(popt[2])
    mu_err, sig_err = float(perr[1]), float(perr[2])
    out = {"n_window": float(nw), "mu": mu, "mu_err": mu_err,
           "sigma": sig, "sigma_err": sig_err}
    if (np.isfinite(mu) and np.isfinite(mu_err) and mu_err > 0
            and np.isfinite(sig) and sig > 0 and lo <= mu <= hi):
        out["converged"] = True
    else:
        out["converged"] = False
        out["error"] = "non-finite or out-of-window parameter"
    return out


def _fit_gl_lowstat(counts, spec, tag=""):
    centers = C.bin_centers(spec)
    lo, hi = spec["fit"]
    m = (centers >= lo) & (centers <= hi)
    x = centers[m]
    y = np.asarray(counts, dtype=np.float64)[m]
    nw = float(y.sum())
    if x.size < 5:
        return {"n_window": float(nw), "converged": False,
                "error": "too few bins in fit window"}
    x0 = float(x.mean())
    base = float(np.median(np.sort(y)[:max(3, len(y) // 6)]))
    peak = float(max(y.max() - base, 1.0))
    width_guess = max(0.005, 0.02 * (hi - lo) / 2.0)
    p0 = [peak, float(x[int(np.argmax(y))]), width_guess, base, 0.0]
    bounds = ([0.0, lo, 0.0005, 0.0, -np.inf], [np.inf, hi, 0.6, np.inf, np.inf])
    try:
        popt, pcov = optimize.curve_fit(
            lambda xv, amp, mu, sig, b0, b1: C._gauss_lin(xv, amp, mu, sig, b0, b1, x0),
            x, y, p0=p0, bounds=bounds, maxfev=200000)
        perr = np.sqrt(np.clip(np.diag(pcov), 0.0, None))
    except Exception as exc:  # noqa: BLE001
        return {"n_window": float(nw), "converged": False,
                "error": "%s: %s" % (type(exc).__name__, exc)}
    mu, sig = float(popt[1]), float(popt[2])
    mu_err, sig_err = float(perr[1]), float(perr[2])
    out = {"n_window": float(nw), "mu": mu, "mu_err": mu_err,
           "sigma": sig, "sigma_err": sig_err}
    if (np.isfinite(mu) and np.isfinite(mu_err) and mu_err > 0
            and np.isfinite(sig) and sig > 0 and lo <= mu <= hi):
        out["converged"] = True
    else:
        out["converged"] = False
        out["error"] = "non-finite or out-of-window parameter"
    return out


def fit_degeneracy(fit, spec=None, m_ref=None):
    """Return a reason string when a converged fit is not a usable peak fit.

    Two failure modes are covered:

    * the fit sits on a parameter bound (sigma at the 0.5 MeV lower bound,
      sigma at the 0.6 GeV upper bound, mu at a fit-window edge).  Unweighted
      least squares on a *weighted* histogram can lock onto one high-weight
      bin at low occupancy and drive sigma to the lower bound.
    * the fitted sigma is inconsistent with the weighted sigma68 of the same
      cell (m_ref['sigma68']).  Sparse weighted histograms (small sum_w over
      many bins, even with a healthy n_eff) can produce a narrow spike that is
      formally converged but does not describe the observed peak.

    Such fits must not be used for a Delta: the taskbook requires null + reason
    for degenerate fits.
    """
    if not fit.get("converged"):
        return fit.get("error") or "fit not converged"
    sig = fit.get("sigma")
    mu = fit.get("mu")
    if sig is None or not np.isfinite(sig):
        return "non-finite sigma"
    if sig <= FIT_SIGMA_FLOOR:
        return "sigma at fit lower bound (%.6g GeV <= %.6g GeV)" % (sig, FIT_SIGMA_FLOOR)
    if sig >= FIT_SIGMA_CEIL:
        return "sigma at fit upper bound (%.6g GeV >= %.6g GeV)" % (sig, FIT_SIGMA_CEIL)
    if spec is not None and mu is not None and np.isfinite(mu):
        lo, hi = spec["fit"]
        if mu <= lo + FIT_MU_EDGE_MARGIN or mu >= hi - FIT_MU_EDGE_MARGIN:
            return "mu at fit-window edge (%.6g GeV, window [%.3f, %.3f])" % (mu, lo, hi)
    if m_ref is not None and sig is not None and np.isfinite(sig):
        s68 = m_ref.get("sigma68") if isinstance(m_ref, dict) else None
        if s68 is not None and np.isfinite(s68) and s68 > 0.0:
            ratio = float(sig) / float(s68)
            if ratio < FIT_SIGMA68_RATIO_MIN or ratio > FIT_SIGMA68_RATIO_MAX:
                return ("fit sigma %.6g GeV is inconsistent with weighted sigma68 "
                        "%.6g GeV in the same cell (ratio %.3g outside [%.2g, %.2g])"
                        % (sig, s68, ratio, FIT_SIGMA68_RATIO_MIN, FIT_SIGMA68_RATIO_MAX))
    return None


def fit_w(counts, spec, model, tag="", ws=None, m_ref=None):
    """Fit one weighted histogram.  Gate: n_eff >= 200.

    Fit-method switch follows G4 exactly in weighted-count units:
    sum(w) < 500 -> local low-statistics copy (G4: n_window<500), else the
    T4b fit cores (t4_anchorfit.fit_hist / local gauss+linear).  The n_eff
    gate is separate and only decides whether a fit is attempted at all.
    """
    if ws is None:
        ws = {"sum_w": window_counts(counts, spec)}
    out = {
        "n_window": int(round(float(ws["sum_w"]))),
        "sum_w": float(ws.get("sum_w", float("nan"))),
        "sum_w2": float(ws.get("sum_w2", float("nan"))) if "sum_w2" in ws else None,
        "n_eff": float(ws.get("n_eff", float("nan"))) if "n_eff" in ws else None,
        "converged": False,
    }
    neff = out["n_eff"]
    if neff is not None and np.isfinite(neff) and neff < N_EFF_MIN:
        out["error"] = "n_eff<%d (fit not attempted)" % int(N_EFF_MIN)
        out["fit_method"] = "none"
        return out
    sumw = float(out["sum_w"]) if out["sum_w"] is not None else float("nan")
    if np.isfinite(sumw) and sumw < FIT_LOWSTAT_SUMW:
        fit = (_fit_anchor_lowstat if model == "modelA" else _fit_gl_lowstat)(counts, spec, tag)
        out["fit_method"] = "anchor_copy_lowstat" if model == "modelA" else "gauss_linear_lowstat"
    else:
        fit = C.fit_model_a(counts, spec, tag) if model == "modelA" else C.fit_model_b(counts, spec, tag)
        out["fit_method"] = "t4_anchorfit.fit_hist" if model == "modelA" else "local_gauss_linear"
    for k in ("n_window", "converged", "mu", "mu_err", "sigma", "sigma_err"):
        if k in fit:
            out[k] = fit[k]
    if fit.get("error"):
        out["error"] = fit["error"]
    out["converged"] = bool(fit.get("converged", False))
    out["degenerate"] = False
    if out["converged"]:
        why = fit_degeneracy(fit, spec, m_ref=m_ref)
        if why is not None:
            out["degenerate"] = True
            out["converged"] = False
            out["error"] = "degenerate: " + why
    return out


def cell_status(neff_base, neff_alt, fits):
    mn = min(float(neff_base), float(neff_alt))
    if mn < N_EFF_MIN:
        return "insufficient"
    if any(fits[m][s].get("degenerate") for m in ROLES for s in SIDES):
        return "degenerate"
    if mn < N_EFF_LOWSTAT_MAX:
        return "low_statistics"
    if not all(fits[m][s].get("converged") for m in ROLES for s in SIDES):
        return "unconverged"
    return "ok"


# --------------------------------------------------------------------------- #
# delta + errors
# --------------------------------------------------------------------------- #
def delta(fit_alt, fit_base, key):
    """(key_FSR - key_noFSR)/key_noFSR with the independent-sample error."""
    if not (fit_alt.get("converged") and fit_base.get("converged")):
        return None
    a, b = fit_alt.get(key), fit_base.get(key)
    ea, eb = fit_alt.get(key + "_err"), fit_base.get(key + "_err")
    if a is None or b is None or ea is None or eb is None or b == 0.0:
        return None
    return {"value": float((a - b) / b),
            "err": float(math.hypot(ea, eb) / abs(b))}


def paired_error(deltas_b, min_batches=3):
    """Batch-paired error: std(ddof=1)/sqrt(n_b) over per-batch deltas."""
    d = np.asarray([x for x in deltas_b if x is not None], dtype=np.float64)
    n = int(d.size)
    if n < min_batches:
        return {"err": None, "n_batches": n,
                "reason": "fewer than %d usable paired batches" % min_batches}
    sd = float(np.std(d, ddof=1)) if n >= 2 else 0.0
    return {"err": float(sd / math.sqrt(n)), "n_batches": n,
            "std": sd, "values": [float(x) for x in d]}


# --------------------------------------------------------------------------- #
# weighted KS (self-implemented; scipy ks_2samp is unweighted only)
# --------------------------------------------------------------------------- #
def _ks_pvalue_asym(D, n1, n2):
    """Asymptotic two-sample Kolmogorov p (Numerical Recipes form)."""
    en = math.sqrt(n1 * n2 / float(n1 + n2)) if n1 > 0 and n2 > 0 else 0.0
    if en <= 0:
        return None
    lam = (en + 0.12 + 0.11 / en) * D
    if lam <= 0:
        return 1.0
    s = 0.0
    for k in range(1, 101):
        term = 2.0 * (-1.0) ** (k - 1) * math.exp(-2.0 * k * k * lam * lam)
        s += term
        if abs(term) < 1e-12:
            break
    return float(min(1.0, max(0.0, s)))


def weighted_ks(x, wx, y, wy):
    """Weighted two-sample KS statistic.

    Implementation: both samples are pooled and sorted once; the normalised
    cumulative weight of each sample is evaluated on every pooled value
    (searchsorted, side='right'); D = max |F_x - F_y| over the pooled support.
    p-value: asymptotic Kolmogorov formula with EFFECTIVE sample sizes
    n_eff = (sum w)^2 / sum w^2.  There is no exact null distribution for the
    weighted two-sample KS; the p value is therefore approximate and D is the
    primary statistic (it reduces to the standard two-sample KS when all
    weights are equal).
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    wx = np.asarray(wx, dtype=np.float64)
    wy = np.asarray(wy, dtype=np.float64)
    if x.size == 0 or y.size == 0:
        return {"D": None, "p_value": None, "reason": "empty sample"}
    ox = np.argsort(x, kind="mergesort")
    oy = np.argsort(y, kind="mergesort")
    xs, ys = x[ox], y[oy]
    cx = np.cumsum(wx[ox])
    cy = np.cumsum(wy[oy])
    tx, ty = float(cx[-1]), float(cy[-1])
    if tx <= 0 or ty <= 0:
        return {"D": None, "p_value": None, "reason": "non-positive total weight"}
    cx /= tx
    cy /= ty
    grid = np.union1d(xs, ys)
    fx = cx[np.searchsorted(xs, grid, side="right") - 1]
    fy = cy[np.searchsorted(ys, grid, side="right") - 1]
    fx = np.where(np.searchsorted(xs, grid, side="right") == 0, 0.0, fx)
    fy = np.where(np.searchsorted(ys, grid, side="right") == 0, 0.0, fy)
    D = float(np.max(np.abs(fx - fy)))
    n1 = float(tx * tx / np.sum(wx * wx))
    n2 = float(ty * ty / np.sum(wy * wy))
    p = _ks_pvalue_asym(D, n1, n2)
    return {"D": D, "p_value": p, "n_eff_x": n1, "n_eff_y": n2,
            "n_x": int(x.size), "n_y": int(y.size),
            "sum_w_x": tx, "sum_w_y": ty}


def weighted_quantiles(values, weights, qs=(0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)):
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if v.size == 0:
        return {str(q): None for q in qs}
    o = np.argsort(v, kind="mergesort")
    vs, ws = v[o], w[o]
    cw = np.cumsum(ws)
    tot = float(cw[-1])
    if tot <= 0:
        return {str(q): None for q in qs}
    cw = cw / tot
    out = {}
    for q in qs:
        i = int(np.searchsorted(cw, q, side="left"))
        i = min(i, vs.size - 1)
        out[str(q)] = float(vs[i])
    return out


def weighted_median_sigma68(values, weights):
    q = weighted_quantiles(values, weights,
                           (0.15865525393145707, 0.5, 0.8413447460685429))
    lo = q["0.15865525393145707"]
    med = q["0.5"]
    hi = q["0.8413447460685429"]
    if lo is None or med is None or hi is None:
        return None
    return {"median": med, "sigma68": float(0.5 * (hi - lo)), "n": int(np.asarray(values).size)}


# --------------------------------------------------------------------------- #
# batch map (K4 raw CSV <-> npz row blocks)
# --------------------------------------------------------------------------- #
def load_batch_blocks(state, subset, n_rows):
    """Return per-batch row blocks for a K4 merge product.

    K4 merge concatenates raw CSVs in sorted(glob) order; each batch entry in
    '<state>_<subset>_biased_v1_batches.json' carries its csv path and row count.
    Blocks are only trusted when sum(csv_rows) == n_rows (otherwise a malformed
    CSV line was skipped by the merger and the offsets would drift).
    """
    path = os.path.join(BIAS_DIR, bias_stem(state, subset) + "_batches.json")
    if not os.path.isfile(path):
        return None, {"status": "missing", "path": path,
                      "reason": "batch list not found; paired errors unavailable"}
    doc = read_json(path)
    batches = doc.get("batches") or []
    if not batches:
        return None, {"status": "empty", "path": path, "reason": "no batches listed"}
    batches = sorted(batches, key=lambda b: b.get("csv", ""))
    total = int(sum(int(b.get("csv_rows", 0)) for b in batches))
    blocks = []
    off = 0
    for b in batches:
        n = int(b.get("csv_rows", 0))
        blocks.append({"tag": b.get("tag"), "seed": int(b.get("seed", -1)),
                       "csv": b.get("csv"), "start": off, "end": off + n, "n": n})
        off += n
    info = {
        "status": "ok" if total == int(n_rows) else "row_count_mismatch",
        "path": path, "source_sha256": sha256_file(path),
        "n_batches": len(blocks), "n_rows_sum": total, "n_rows_npz": int(n_rows),
        "seeds": [b["seed"] for b in blocks],
        "reason": None if total == int(n_rows) else
        ("sum(csv_rows)=%d != npz rows=%d; paired batch slicing disabled" % (total, n_rows)),
    }
    if total != int(n_rows):
        return None, info
    return blocks, info


def slice_by_batch(values, blocks, i):
    if i < 0 or i >= len(blocks):
        return values[:0]
    b = blocks[i]
    return values[b["start"]:b["end"]]