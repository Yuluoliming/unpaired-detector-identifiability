r"""Shared helpers for T4b G4 (FSR vs no-FSR anchor impact).

Copied constants (provenance)
-----------------------------
ETA_EDGES / PT_EDGES: dimuon_anchor/code/measure_anchor.py lines 47-48
  sha256 49C01C5286EFA8EC6654DB36851670D02C1AC568514577A0E1C7AEE7ECCA5108
psi2s REGION: same file lines 53-54
  (m_edges 3.45..4.10 step 0.001, fit 3.50..4.05, sb ((3.50,3.60),(3.80,4.05)))
jpsi / ups1s REGIONS: code/t4_anchorfit.py
  sha256 CACF403F6A00480C17F955FE39E92A66A79BCFFC9D44427D6F4DEBD675C7554C
Binning (gen-level): measure_anchor.py lines 220-225
  abseta = 0.5*(|eta1|+|eta2|), apt = 0.5*(pt1+pt2),
  ieta/ipt = clip(searchsorted(EDGES, v, side='right')-1, 0, n-2)

The stub model (repo/src/otus_fastsim/models/stub_gauss.py) defines
  cell = bucket(|eta|, [0,.6,1.2,1.8,2.4])*5 + bucket(pt, [3.5,5,8,15,40,200])
  r_k  = med[cell] + sigma68[cell]*z[:,0], d_eta=d_phi=0,
  pt_reco = pt/(1+r_k), eta_reco = eta, phi_reco = fold_phi(phi)
with the golden-values sample key 'pass_dxy_eq_1' (cut B).
"""

import hashlib
import json
import math
import os
import sys
import warnings
from datetime import datetime, timezone

import numpy as np
from scipy import optimize

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
for _p in (HERE, REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)

M_MU = 0.1056583755  # GeV
DEFAULT_SEED = 20261106
MODEL_PATH = os.path.join(REPO, "artifacts", "stub_gauss_io_v1.onnx")

ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
PT_EDGES = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0])

REGIONS = {
    "jpsi": dict(m_edges=np.arange(2.55, 3.60, 0.0005), fit=(2.60, 3.55),
                 sb=((2.60, 2.85), (3.30, 3.55)), natural=0.0),
    "psi2s": dict(m_edges=np.arange(3.45, 4.10, 0.0010), fit=(3.50, 4.05),
                  sb=((3.50, 3.60), (3.80, 4.05)), natural=0.0),
    "ups1s": dict(m_edges=np.arange(9.00, 9.92, 0.0010), fit=(9.10, 9.86),
                  sb=((9.10, 9.25), (9.65, 9.86)), natural=0.0),
}

PRIOR_COLS = ("m", "pt", "y", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2")

FLAG_NAMES = ("pt_below_min", "pt_above_max", "eta_outside", "invalid")

API_SIGNATURE = (
    "otus_fastsim.api.sample(q, pt, eta, phi, n_samples=1, seed=<seed>) -> "
    "structured ndarray shape (n,1) with fields pt_reco f4, eta_reco f4, "
    "phi_reco f4, q_reco i1, flags u1; deterministic for fixed inputs+seed"
)


# --------------------------------------------------------------------------- #
# small utilities
# --------------------------------------------------------------------------- #
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_record(path, role, rows=None):
    p = os.path.abspath(path)
    rec = {
        "role": role,
        "path": p,
        "size_bytes": os.path.getsize(p),
        "sha256": sha256_file(p),
    }
    if rows is not None:
        rec["rows"] = int(rows)
    return rec


def utcnow_iso():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def json_clean(obj):
    if isinstance(obj, dict):
        return {str(k): json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        obj = float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def cell_label(ieta, ipt):
    return "e%dp%d" % (int(ieta), int(ipt))


def cell_bounds(ieta, ipt):
    return (
        float(ETA_EDGES[ieta]), float(ETA_EDGES[ieta + 1]),
        float(PT_EDGES[ipt]), float(PT_EDGES[ipt + 1]),
    )


# --------------------------------------------------------------------------- #
# prior loading / concatenation
# --------------------------------------------------------------------------- #
def load_npz_prior(path, state):
    """Load one prior npz. Prefers '<state>__<col>' keys, falls back to bare '<col>'."""
    path = os.path.abspath(path)
    out = {}
    with np.load(path, allow_pickle=False) as d:
        files = set(d.files)
        for c in PRIOR_COLS:
            pref = state + "__" + c
            key = pref if pref in files else (c if c in files else None)
            if key is None:
                raise KeyError("%s: neither %r nor %r present (keys sample: %s)"
                               % (path, pref, c, sorted(files)[:6]))
            out[c] = np.asarray(d[key], dtype=np.float64)
    n = int(len(out["m"]))
    for c in PRIOR_COLS:
        if len(out[c]) != n:
            raise ValueError("%s: column %r has %d rows, expected %d" % (path, c, len(out[c]), n))
        if not np.all(np.isfinite(out[c])):
            raise ValueError("%s: column %r has non-finite values" % (path, c))
    qv = np.unique(np.concatenate([out["q1"], out["q2"]]))
    if not np.all(np.isin(qv, (-1.0, 1.0))):
        raise ValueError("%s: charges not in {-1,+1}: %r" % (path, qv))
    if np.any(out["pt1"] <= 0) or np.any(out["pt2"] <= 0):
        raise ValueError("%s: non-positive muon pt" % path)
    out["n"] = n
    return out


def concat_priors(parts):
    if len(parts) == 1:
        return parts[0]
    out = {}
    for c in PRIOR_COLS:
        out[c] = np.concatenate([np.asarray(p[c], dtype=np.float64) for p in parts])
    out["n"] = int(len(out["m"]))
    return out


def interleave_pairs(p):
    """Row order: [mu1_0, mu2_0, mu1_1, mu2_1, ...] so api row 2i+0/1 are pair i."""
    n = int(p["n"])
    q = np.empty(2 * n, dtype=np.float64)
    pt = np.empty(2 * n, dtype=np.float64)
    eta = np.empty(2 * n, dtype=np.float64)
    phi = np.empty(2 * n, dtype=np.float64)
    q[0::2] = p["q1"]; q[1::2] = p["q2"]
    pt[0::2] = p["pt1"]; pt[1::2] = p["pt2"]
    eta[0::2] = p["eta1"]; eta[1::2] = p["eta2"]
    phi[0::2] = p["phi1"]; phi[1::2] = p["phi2"]
    return q, pt, eta, phi


# --------------------------------------------------------------------------- #
# smear + reconstruct
# --------------------------------------------------------------------------- #
def api_sample(q, pt, eta, phi, seed):
    from otus_fastsim.api import sample
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        res = sample(q, pt, eta, phi, n_samples=1, seed=seed)
    out = {}
    for f in ("pt_reco", "eta_reco", "phi_reco"):
        out[f] = np.asarray(res[f], dtype=np.float64).reshape(-1)
    out["q_reco"] = np.asarray(res["q_reco"]).reshape(-1)
    out["flags"] = np.asarray(res["flags"]).reshape(-1).astype(np.uint8)
    return out


def smear_prior(p, seed=DEFAULT_SEED):
    q, pt, eta, phi = interleave_pairs(p)
    return api_sample(q, pt, eta, phi, seed)


def flags_summary(flags):
    f = np.asarray(flags, dtype=np.uint8).reshape(-1)
    out = {name: int(np.count_nonzero(f & np.uint8(1 << i)))
           for i, name in enumerate(FLAG_NAMES)}
    out["any_nonzero"] = int(np.count_nonzero(f))
    out["total"] = int(f.size)
    return out


def invariant_mass(pt1, eta1, phi1, pt2, eta2, phi2, m=M_MU):
    px = pt1 * np.cos(phi1) + pt2 * np.cos(phi2)
    py = pt1 * np.sin(phi1) + pt2 * np.sin(phi2)
    pz = pt1 * np.sinh(eta1) + pt2 * np.sinh(eta2)
    e = np.sqrt((pt1 * np.cosh(eta1)) ** 2 + m * m) + np.sqrt((pt2 * np.cosh(eta2)) ** 2 + m * m)
    return np.sqrt(np.clip(e * e - (px * px + py * py + pz * pz), 0.0, None))


def kinematics(p, sm, with_gen=True):
    """m_reco and RECO cell indices from smeared four-vectors; gen indices kept for checks."""
    pt1 = sm["pt_reco"][0::2]
    pt2 = sm["pt_reco"][1::2]
    eta1 = sm["eta_reco"][0::2]
    eta2 = sm["eta_reco"][1::2]
    phi1 = sm["phi_reco"][0::2]
    phi2 = sm["phi_reco"][1::2]
    m_reco = invariant_mass(pt1, eta1, phi1, pt2, eta2, phi2)
    # primary binning: RECO kinematics (Lead 2026-11-06: smear -> acceptance -> bin reco)
    abseta = 0.5 * (np.abs(eta1) + np.abs(eta2))
    apt = 0.5 * (pt1 + pt2)
    ie = np.clip(np.searchsorted(ETA_EDGES, abseta, side="right") - 1,
                 0, len(ETA_EDGES) - 2).astype(np.int64)
    ip = np.clip(np.searchsorted(PT_EDGES, apt, side="right") - 1,
                 0, len(PT_EDGES) - 2).astype(np.int64)
    # comparison-only gen-level binning (unsmeared prior quantities)
    abseta_gen = 0.5 * (np.abs(p["eta1"]) + np.abs(p["eta2"]))
    apt_gen = 0.5 * (p["pt1"] + p["pt2"])
    ie_gen = np.clip(np.searchsorted(ETA_EDGES, abseta_gen, side="right") - 1,
                     0, len(ETA_EDGES) - 2).astype(np.int64)
    ip_gen = np.clip(np.searchsorted(PT_EDGES, apt_gen, side="right") - 1,
                     0, len(PT_EDGES) - 2).astype(np.int64)
    out = {
        "m_reco": m_reco,
        "m_gen": np.asarray(p["m"], dtype=np.float64) if with_gen else None,
        "abseta": abseta,
        "apt": apt,
        "ieta": ie,
        "ipt": ip,
        "abseta_gen": abseta_gen,
        "apt_gen": apt_gen,
        "ieta_gen": ie_gen,
        "ipt_gen": ip_gen,
        "pt1_reco": pt1,
        "pt2_reco": pt2,
        "eta1_reco": eta1,
        "eta2_reco": eta2,
        "n": int(len(m_reco)),
    }
    return out


# --------------------------------------------------------------------------- #
# histogram (same binning as measure_anchor.py lines 226-232)
# --------------------------------------------------------------------------- #
def bin_centers(spec):
    edges = spec["m_edges"]
    return 0.5 * (edges[:-1] + edges[1:])


def histogram_1d(values, spec):
    edges = spec["m_edges"]
    im = np.searchsorted(edges, values, side="right") - 1
    ok = (im >= 0) & (im < len(edges) - 1)
    counts = np.zeros(len(edges) - 1, dtype=np.float64)
    if np.any(ok):
        np.add.at(counts, im[ok], 1.0)
    return counts


def n_window(counts, spec):
    c = bin_centers(spec)
    lo, hi = spec["fit"]
    sel = (c >= lo) & (c <= hi)
    return float(counts[sel].sum())


# --------------------------------------------------------------------------- #
# fit model A: t4_anchorfit.fit_hist (Gaussian + quadratic background)
# --------------------------------------------------------------------------- #
def _compact_fit(r):
    out = {
        "n_window": int(round(float(r.get("n_window", 0.0)))),
        "converged": bool(r.get("converged", False)),
    }
    for k in ("mu", "mu_err", "sigma", "sigma_err"):
        v = r.get(k)
        out[k] = float(v) if v is not None else None
    if r.get("error"):
        out["error"] = str(r["error"])
    return out


def fit_model_a(counts, spec, tag=""):
    import t4_anchorfit as af
    nw = n_window(counts, spec)
    if nw < 500:
        # t4_anchorfit.fit_slice returns before setting 'sideband' in this case,
        # which makes its fit_hist wrapper raise KeyError; short-circuit instead.
        return {"n_window": int(round(nw)), "converged": False, "error": "n_window<500"}
    r = af.fit_hist(counts, spec, "gauss", tag, None)
    return _compact_fit(r)


# --------------------------------------------------------------------------- #
# fit model B: Gaussian + linear background, same window and bins
# --------------------------------------------------------------------------- #
def _gauss_lin(x, amp, mu, sig, b0, b1, x0):
    d = x - x0
    return amp * np.exp(-0.5 * ((x - mu) / sig) ** 2) + b0 + b1 * d


def fit_model_b(counts, spec, tag=""):
    centers = bin_centers(spec)
    lo, hi = spec["fit"]
    sel = (centers >= lo) & (centers <= hi)
    x = centers[sel]
    y = np.asarray(counts, dtype=np.float64)[sel]
    res = {"n_window": int(round(float(y.sum()))), "converged": False}
    if y.sum() < 500:
        res["error"] = "n_window<500"
        return res
    x0 = float(x.mean())
    base = float(np.median(np.sort(y)[:max(3, len(y) // 6)]))
    peak = float(max(y.max() - base, 1.0))
    width_guess = max(0.005, 0.02 * (hi - lo) / 2.0)
    p0 = [peak, float(x[np.argmax(y)]), width_guess, base, 0.0]
    bounds = ([0.0, lo, 0.0005, 0.0, -np.inf], [np.inf, hi, 0.6, np.inf, np.inf])
    try:
        popt, pcov = optimize.curve_fit(
            lambda xv, amp, mu, sig, b0, b1: _gauss_lin(xv, amp, mu, sig, b0, b1, x0),
            x, y, p0=p0, bounds=bounds, maxfev=200000,
        )
        perr = np.sqrt(np.clip(np.diag(pcov), 0.0, None))
    except Exception as exc:  # noqa: BLE001 - report the literal failure
        res["error"] = "%s: %s" % (type(exc).__name__, exc)
        return res
    mu = float(popt[1])
    sig = float(popt[2])
    mu_err = float(perr[1])
    sig_err = float(perr[2])
    res.update(mu=mu, mu_err=mu_err, sigma=sig, sigma_err=sig_err)
    if (np.isfinite(mu) and np.isfinite(mu_err) and mu_err > 0
            and np.isfinite(sig) and sig > 0 and lo <= mu <= hi):
        res["converged"] = True
    else:
        res["error"] = "non-finite or out-of-window parameter"
    return res


# --------------------------------------------------------------------------- #
# differences
# --------------------------------------------------------------------------- #
def relative(fsr_fit, base_fit, key):
    """(key_FSR - key_noFSR)/key_noFSR; err = sqrt(eFSR^2+eBase^2)/|key_noFSR|."""
    if not (fsr_fit.get("converged") and base_fit.get("converged")):
        return None
    a = fsr_fit.get(key)
    b = base_fit.get(key)
    ea = fsr_fit.get(key + "_err")
    eb = base_fit.get(key + "_err")
    if a is None or b is None or ea is None or eb is None or b == 0.0:
        return None
    return {
        "value": float((a - b) / b),
        "err": float(math.hypot(ea, eb) / abs(b)),
    }
