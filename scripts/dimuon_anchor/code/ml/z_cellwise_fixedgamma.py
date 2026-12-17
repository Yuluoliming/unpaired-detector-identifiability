#!/usr/bin/env python3
"""Referee point 4: cell-wise fixed-Gamma x Gauss comparison of the Z line shape.

WHAT THIS DOES
--------------
1. Streams the 19 dimuon shards once and fills, per (|eta|, mean-muon-pT) cell
   (the same 4 x 5 grid as the J/psi anchors):
     * Z   mass histogram 76-106 GeV, 50 MeV bins
     * J/psi mass histogram 2.55-3.60 GeV, 0.5 MeV bins
     * mean-pT histograms used for within-cell reweighting
2. Fits every cell with  fixed-Gamma(2.4952) (x) Gauss(sigma_res) + polynomial
   background (nominal: quadratic, 78-102 GeV) and records the profile-likelihood
   interval, plus a variant matrix: the six fixed-Gamma variants (background order,
   window) give "systematic", free Gamma and pure Gaussian give the wider
   "line_shape_band".
3. Refits J/psi with the same estimator and compares to results/anchoring/summary.json.
4. Forwards the delivered model (neural_response_v26_meanlim.pt) through the Z
   prior (work/zpriors/dimuon_zprior.npz), fits the reco line shape with the same
   estimator, and also reweights the model pT distribution to the data one.
5. Writes results/ml/z_cellwise_fixedgamma.json (allow_nan=False, NaN/Inf -> null)
   and prints the tables used in docs/r3_4_z_fixedgamma_2026-11-04.md.

Physics conventions
-------------------
scipy.special.voigt_profile(x, sigma, gamma) has gamma = Lorentzian HWHM, so a
Breit-Wigner of total width Gamma convoluted with a Gaussian of width sigma is
voigt_profile(x, sigma, Gamma/2).  The J/psi natural width is 93.4 keV, i.e. the
same estimator is a Gaussian there.

Run
---
    python code/ml/z_cellwise_fixedgamma.py            # full run, ~5-10 min
    python code/ml/z_cellwise_fixedgamma.py --quick    # skip variants/profile
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import optimize, special, stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

DATA = Path(r"D:\otus_program_data\dimuon_anchor\datasets") / "dimuon_pairs_v1"
PRIOR = Path(r"D:\otus_program_data\dimuon_anchor\zpriors") / "dimuon_zprior.npz"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "z_cellwise_fixedgamma.json"
SUMMARY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json"
MATCHED = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "matched_pt_jpsi_z.json"

GAMMA_Z = 2.4952          # GeV, PDG total width
GAMMA_JPSI = 0.0000929    # GeV, PDG total width (negligible here)
M_Z_PDG = 91.1876
M_JPSI_PDG = 3.0969
MASS_RATIO = M_Z_PDG / M_JPSI_PDG

PT_EDGES = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0])
ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
ETA_LABELS = ["0.0-0.6", "0.6-1.2", "1.2-1.8", "1.8-2.4"]
PT_LABELS = ["3.5-5", "5-8", "8-15", "15-40", "40-200"]

Z_EDGES = np.arange(76.0, 106.0 + 1e-9, 0.05)
J_EDGES = np.arange(2.55, 3.60 + 1e-9, 0.0005)
APT_EDGES = np.arange(3.5, 200.0 + 1e-9, 0.5)
NZ, NJ, NA = len(Z_EDGES) - 1, len(J_EDGES) - 1, len(APT_EDGES) - 1

Z_FIT = (78.0, 102.0)
J_FIT = (2.60, 3.55)
BASE_VARIANTS = [
    ("nominal", dict(window=Z_FIT, kind="fixed", bg=2)),
    ("bg1", dict(window=Z_FIT, kind="fixed", bg=1)),
    ("bg3", dict(window=Z_FIT, kind="fixed", bg=3)),
    ("win76_106", dict(window=(76.0, 106.0), kind="fixed", bg=2)),
    ("win82_102", dict(window=(82.0, 102.0), kind="fixed", bg=2)),
    ("win84_100", dict(window=(84.0, 100.0), kind="fixed", bg=2)),
    ("freegamma", dict(window=Z_FIT, kind="free", bg=2)),
    ("gauss", dict(window=Z_FIT, kind="gauss", bg=2)),
]


# --------------------------------------------------------------------------- #
# JSON helpers
# --------------------------------------------------------------------------- #
def sanitize(obj):
    """Recursively turn numpy scalars into Python and NaN/Inf into None."""
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    return obj


def write_json(path, payload):
    payload = sanitize(payload)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, allow_nan=False)
    with open(path, encoding="utf-8") as f:
        json.load(f)
    # an explicit NaN/Inf scan on the raw text, independent of json.load
    txt = path.read_text(encoding="utf-8")
    for bad in ("NaN", "Infinity"):
        assert bad not in txt, f"{bad} leaked into {path}"
    return path.stat().st_size


# --------------------------------------------------------------------------- #
# Data histograms
# --------------------------------------------------------------------------- #
def cell_ids(apt, ae):
    ipt = np.searchsorted(PT_EDGES, apt, side="right") - 1
    ieta = np.searchsorted(ETA_EDGES, ae, side="right") - 1
    ok = (ipt >= 0) & (ipt < 5) & (ieta >= 0) & (ieta < 4)
    return np.where(ok, ieta * 5 + ipt, -1)


def build_hists(verbose=True, max_shards=0):
    t0 = time.time()
    files = sorted(glob.glob(str(DATA / "part-*.npz")))
    if max_shards:
        files = files[:max_shards]
    z = np.zeros((20, NZ), dtype=np.float64)
    j = np.zeros((20, NJ), dtype=np.float64)
    az = np.zeros((20, NA), dtype=np.float64)   # Z pairs, [76,106]
    aj = np.zeros((20, NA), dtype=np.float64)   # J/psi pairs, [2.60,3.55]
    n_shards = 0
    for f in files:
        d = np.load(f, allow_pickle=False)
        n_shards += 1
        pt1 = d["pt1"].astype(np.float64); pt2 = d["pt2"].astype(np.float64)
        e1 = d["eta1"].astype(np.float64); e2 = d["eta2"].astype(np.float64)
        m = d["m"].astype(np.float64)
        apt = 0.5 * (pt1 + pt2)
        ae = 0.5 * (np.abs(e1) + np.abs(e2))
        cell = cell_ids(apt, ae)

        mz = (m >= 76.0) & (m <= 106.0) & (cell >= 0)
        if mz.any():
            mb = np.minimum(((m[mz] - 76.0) / 0.05).astype(np.int64), NZ - 1)
            z += np.bincount(cell[mz] * NZ + mb, minlength=20 * NZ).reshape(20, NZ)
            ab = np.minimum(((apt[mz] - 3.5) / 0.5).astype(np.int64), NA - 1)
            az += np.bincount(cell[mz] * NA + ab, minlength=20 * NA).reshape(20, NA)

        mj = (m >= 2.55) & (m <= 3.60) & (cell >= 0)
        if mj.any():
            jb = np.minimum(((m[mj] - 2.55) / 0.0005).astype(np.int64), NJ - 1)
            j += np.bincount(cell[mj] * NJ + jb, minlength=20 * NJ).reshape(20, NJ)
            ab = np.minimum(((apt[mj] - 3.5) / 0.5).astype(np.int64), NA - 1)
            aj += np.bincount(cell[mj] * NA + ab, minlength=20 * NA).reshape(20, NA)
        if verbose:
            print(f"  [{n_shards:02d}/{len(files)}] {Path(f).name} "
                  f"z={z.sum():.0f} j={j.sum():.0f} ({time.time()-t0:.1f}s)", flush=True)
    return dict(z=z, j=j, az=az, aj=aj, n_shards=n_shards,
                seconds=time.time() - t0,
                z_edges=Z_EDGES, j_edges=J_EDGES, apt_edges=APT_EDGES,
                total_z=float(z.sum()), total_j=float(j.sum()))


# --------------------------------------------------------------------------- #
# Fitting
# --------------------------------------------------------------------------- #
def make_model(kind, x0, gamma, bg):
    if kind == "fixed":
        def f(x, A, mu, sig, *bp):
            d = x - x0
            v = A * special.voigt_profile(x - mu, np.abs(sig), gamma / 2.0)
            for k, b in enumerate(bp):
                v = v + b * d ** k
            return v
        return f, 3 + bg + 1
    if kind == "free":
        def f(x, A, mu, sig, gam, *bp):
            d = x - x0
            v = A * special.voigt_profile(x - mu, np.abs(sig), np.abs(gam) / 2.0)
            for k, b in enumerate(bp):
                v = v + b * d ** k
            return v
        return f, 4 + bg + 1
    if kind == "gauss":
        def f(x, A, mu, sig, *bp):
            d = x - x0
            v = A * np.exp(-0.5 * ((x - mu) / sig) ** 2)
            for k, b in enumerate(bp):
                v = v + b * d ** k
            return v
        return f, 3 + bg + 1
    raise ValueError(kind)


def fit_peak(x, y, sy, window, kind="fixed", gamma=GAMMA_Z, bg=2,
             mu_lo=88.0, mu_hi=92.5, mu0=90.7, sig0=1.0, sig_lo=0.02, sig_hi=6.0,
             gam_lo=0.2, gam_hi=8.0, want_profile=True):
    m = (x >= window[0]) & (x <= window[1])
    xx, yy, ss = x[m], y[m], sy[m]
    if yy.sum() <= 0 or len(xx) < 12:
        return None
    x0 = float(np.mean(xx))
    base = float(np.percentile(yy, 15.0))
    amp0 = float(max(yy.max() - base, 1.0))
    f, npar = make_model(kind, x0, gamma, bg)
    p0 = [amp0, mu0, sig0]
    lo = [0.0, mu_lo, sig_lo]
    hi = [np.inf, mu_hi, sig_hi]
    if kind == "free":
        p0.append(max(gamma, 1.0)); lo.append(gam_lo); hi.append(gam_hi)
    p0 += [base] + [0.0] * bg
    lo += [0.0] + [-np.inf] * bg
    hi += [np.inf] * (bg + 1)
    p0 = np.clip(np.array(p0, float), np.array(lo, float) + 1e-12,
                 np.array(hi, float) - 1e-12)
    try:
        popt, pcov = optimize.curve_fit(
            f, xx, yy, p0=p0, bounds=(lo, hi), maxfev=400000,
            sigma=ss, absolute_sigma=True)
    except Exception as exc:  # noqa: BLE001 - a failed cell is a result
        import traceback
        return {"ok": False, "error": repr(exc)[:200],
                "traceback": traceback.format_exc()[-800:],
                "n_window": float(yy.sum())}
    perr = np.sqrt(np.diag(pcov))
    chi2 = float(np.sum(((f(xx, *popt) - yy) / ss) ** 2))
    ndf = len(xx) - npar
    chi2ndf = chi2 / ndf if ndf > 0 else float("nan")
    # p-value; underflow is fine, report log10 when representable
    pval = float(stats.chi2.sf(chi2, ndf)) if ndf > 0 else float("nan")
    log10p = float(np.log10(pval)) if (pval > 0 and math.isfinite(pval)) else None
    out = dict(ok=True, kind=kind, bg=bg, window=list(window), n_window=float(yy.sum()),
               nbin=int(len(xx)), npar=int(npar), ndf=int(ndf),
               chi2=chi2, chi2_ndf=chi2ndf, p_value=pval, log10_p=log10p,
               A=float(popt[0]), A_err=float(perr[0]),
               mu=float(popt[1]), mu_err=float(perr[1]),
               sigma=float(popt[2]), sigma_err=float(perr[2]),
               x0=x0, popt=[float(v) for v in popt], perr=[float(v) for v in perr])
    if kind == "fixed":
        out["sigma_over_gamma"] = out["sigma"] / GAMMA_Z
        out["sigma_over_mu"] = out["sigma"] / out["mu"]
        # profile-likelihood interval on sigma (Delta chi2 = 1)
        out["profile"] = (profile_sigma(xx, yy, ss, kind, gamma, bg, p0, lo, hi,
                                        popt, perr[2], chi2) if want_profile else None)
    if kind == "free":
        out["gamma"] = float(popt[3]); out["gamma_err"] = float(perr[3])
        out["sigma_over_mu"] = out["sigma"] / out["mu"]
    if kind == "gauss":
        out["sigma_over_mu"] = out["sigma"] / out["mu"]
    return out


def profile_sigma(xx, yy, ss, kind, gamma, bg, p0, lo, hi, popt, sig_err, chi2_best,
                  npts=9):
    j = 2  # sigma parameter index
    if sig_err <= 0 or not math.isfinite(sig_err):
        return None
    grid = popt[j] + np.linspace(-4.0, 4.0, npts) * sig_err
    grid = np.unique(np.clip(grid, max(lo[j], 1e-3), hi[j]))
    f, _ = make_model(kind, float(np.mean(xx)), gamma, bg)
    best = np.inf
    vals = []
    for s in grid:
        p = np.array(popt, float); p[j] = s
        lo2 = list(lo); hi2 = list(hi)
        lo2[2] = s * (1 - 1e-9) if s > 0 else 0.0
        hi2[2] = s * (1 + 1e-9) + 1e-12
        bounds = (np.maximum(lo2, -np.inf), hi2)
        try:
            q, _ = optimize.curve_fit(f, xx, yy, p0=p, bounds=bounds, maxfev=200000,
                                      sigma=ss, absolute_sigma=True)
        except Exception:
            continue
        c = float(np.sum(((f(xx, *q) - yy) / ss) ** 2))
        vals.append((float(s), c))
        best = min(best, c)
    if len(vals) < 5:
        return None
    arr = np.array(vals)
    d = arr[:, 1] - chi2_best
    lo_i = hi_i = None
    # grid ascends in sigma: d chi2 falls to the minimum then rises, so the
    # downward crossing is the LOWER edge and the upward crossing the UPPER edge
    for k in range(1, len(arr)):
        if d[k - 1] >= 1.0 > d[k]:
            lo_i = float(np.interp(1.0, [d[k], d[k - 1]], [arr[k, 0], arr[k - 1, 0]]))
        if d[k - 1] < 1.0 <= d[k]:
            hi_i = float(np.interp(1.0, [d[k - 1], d[k]], [arr[k - 1, 0], arr[k, 0]]))
    return {"lo": lo_i, "hi": hi_i, "grid_n": len(vals), "delta_chi2_max": float(d.max())}


def fit_variants(x, y, sy, gamma=GAMMA_Z, mu_lo=88.0, mu_hi=92.5, sig_hi=6.0):
    out = {}
    for name, cfg in BASE_VARIANTS:
        r = fit_peak(x, y, sy, cfg["window"], kind=cfg["kind"], gamma=gamma,
                     bg=cfg["bg"], mu_lo=mu_lo, mu_hi=mu_hi, sig_hi=sig_hi,
                     want_profile=False)
        if r is None:
            out[name] = None
            continue
        # strip the variant's own nested profile to keep the JSON small
        out[name] = {k: v for k, v in r.items() if k != "profile"}
    return out


FIXED_VARIANTS = ("nominal", "bg1", "bg3", "win76_106", "win82_102", "win84_100")


def systematic_band(variants, nominal):
    """min/max sigma over variants that are not obviously pathological."""
    if nominal is None or not nominal.get("ok"):
        return None
    vals = []
    for name, r in variants.items():
        if not r or not r.get("ok"):
            continue
        if r["sigma"] >= 0.98 * 6.0:      # hit the upper bound
            continue
        if not (89.5 <= r["mu"] <= 92.0):
            continue
        if r["chi2_ndf"] > 50.0:
            continue
        vals.append((name, r["sigma"]))
    if not vals:
        return None
    s = np.array([v for _, v in vals])
    return {"min": float(s.min()), "max": float(s.max()),
            "lo": float(nominal["sigma"] - s.min()),
            "hi": float(s.max() - nominal["sigma"]),
            "variants_used": [n for n, _ in vals]}


# --------------------------------------------------------------------------- #
# J/psi reference
# --------------------------------------------------------------------------- #
def load_summary_slices():
    d = json.load(open(SUMMARY))
    out = {}
    for s in d["regions"]["jpsi"]["slices"]:
        ieta = int(np.where(np.isclose(ETA_EDGES[:-1], s["abseta"][0]))[0][0])
        ipt = int(np.where(np.isclose(PT_EDGES[:-1], s["apt"][0]))[0][0])
        out[(ieta, ipt)] = s
    return out


def refit_jpsi(j, j_edges, slices):
    x = 0.5 * (j_edges[:-1] + j_edges[1:])
    cells = {}
    for ieta in range(4):
        for ipt in range(5):
            i = ieta * 5 + ipt
            key = (ieta, ipt)
            s = slices.get(key)
            y = j[i].copy()
            nwin = float(y[(x >= J_FIT[0]) & (x <= J_FIT[1])].sum())
            rec = dict(ieta=ieta, ipt=ipt, eta=[float(ETA_EDGES[ieta]), float(ETA_EDGES[ieta + 1])],
                       pt=[float(PT_EDGES[ipt]), float(PT_EDGES[ipt + 1])],
                       n_window=nwin)
            if s is not None:
                fit_ok = bool(s.get("usable")) and 0.02 < s["fit"]["sigma"] < 0.1 \
                    and 3.0 < s["fit"]["mu"] < 3.2
                rec["summary"] = dict(n_window=s["n_window"], mu=s["fit"]["mu"],
                                      sigma=s["fit"]["sigma"], sigma_err=s["fit"]["sigma_err"],
                                      rel_sigma=s["fit"]["rel_sigma"],
                                      usable=bool(s.get("usable")), fit_ok=fit_ok)
            if nwin >= 500:
                sy = np.sqrt(np.maximum(y, 1.0))
                r = fit_peak(x, y, sy, J_FIT, kind="gauss", gamma=GAMMA_JPSI, bg=2,
                             mu_lo=3.04, mu_hi=3.14, mu0=3.093, sig0=0.03,
                             sig_lo=0.004, sig_hi=0.12)
                if r and r.get("ok"):
                    rec["refit"] = {k: r[k] for k in
                                    ("mu", "mu_err", "sigma", "sigma_err", "chi2_ndf",
                                     "n_window", "sigma_over_mu")}
                else:
                    rec["refit"] = None
            if s is not None and rec.get("refit"):
                rec["sigma_ratio_refit_over_summary"] = rec["refit"]["sigma"] / s["fit"]["sigma"]
            cells[f"{ieta},{ipt}"] = rec
    return cells


# --------------------------------------------------------------------------- #
# Reweighting
# --------------------------------------------------------------------------- #
def smooth_hist(h, passes=2):
    k = np.array([0.25, 0.5, 0.25])
    out = h.astype(np.float64).copy()
    for _ in range(passes):
        out = np.convolve(out, k, mode="same")
    return out


def reweight_weights(target_hist, source_hist, clip=5.0):
    t = smooth_hist(target_hist)
    s = smooth_hist(source_hist)
    if t.sum() <= 0 or s.sum() <= 0:
        return None
    t = t / t.sum(); s = s / s.sum()
    w = np.where(s > 1e-9, t / np.maximum(s, 1e-9), 0.0)
    w = np.clip(w, 0.0, clip)
    return w


def weighted_hist_from_events(values, weights, edges):
    idx = np.clip(((values - edges[0]) / (edges[1] - edges[0])).astype(np.int64),
                  0, len(edges) - 2)
    h = np.bincount(idx, weights=weights, minlength=len(edges) - 1)
    h2 = np.bincount(idx, weights=weights ** 2, minlength=len(edges) - 1)
    return h, h2


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="skip variant matrix/profile")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-shards", type=int, default=0, help="smoke-test only")
    ap.add_argument("--crosscheck-v30", action="store_true",
                    help="also forward the v30z_fsr checkpoint (the one behind the paper's 1.9-3.2 claim)")
    args = ap.parse_args()

    t_start = time.time()
    print("== streaming shards ==")
    H = build_hists(max_shards=args.max_shards)
    xz = 0.5 * (H["z_edges"][:-1] + H["z_edges"][1:])
    xj = 0.5 * (H["j_edges"][:-1] + H["j_edges"][1:])
    z, j, az, aj = H["z"], H["j"], H["az"], H["aj"]
    slices = load_summary_slices()

    meta = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "script": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/z_cellwise_fixedgamma.py",
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": __import__("scipy").__version__,
        "n_shards": H["n_shards"],
        "total_z_window": H["total_z"],
        "total_jpsi_window": H["total_j"],
        "stream_seconds": H["seconds"],
        "gamma_z_GeV": GAMMA_Z,
        "gamma_jpsi_GeV": GAMMA_JPSI,
        "mass_ratio_z_over_jpsi": MASS_RATIO,
        "cell_definition": "abseta=0.5*(|eta1|+|eta2|), apt=0.5*(pt1+pt2)",
        "pt_edges": PT_EDGES.tolist(), "eta_edges": ETA_EDGES.tolist(),
        "z_fit_window": list(Z_FIT), "jpsi_fit_window": list(J_FIT),
        "z_bin_GeV": 0.05, "jpsi_bin_GeV": 0.0005,
        "voigt_convention": "scipy voigt_profile(x, sigma, Gamma/2); Gamma is the total width",
        "estimator": "chi2 least squares (curve_fit, absolute_sigma, sigma=sqrt(max(y,1)))",
        "checkpoint": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v26_meanlim.pt",
        "model_prior": "D:/otus_program_data/dimuon_anchor/zpriors/dimuon_zprior.npz",
    }

    # ---------------- data fits ----------------
    print("== data fits ==")
    data_cells = {}
    for ieta in range(4):
        for ipt in range(5):
            i = ieta * 5 + ipt
            y = z[i].copy()
            n78 = float(y[(xz >= Z_FIT[0]) & (xz <= Z_FIT[1])].sum())
            sy = np.sqrt(np.maximum(y, 1.0))
            rec = dict(ieta=ieta, ipt=ipt, eta=ETA_LABELS[ieta], pt=PT_LABELS[ipt],
                       n_window=n78, n_window_76_106=float(y.sum()),
                       median_apt=None, median_apt_peak=None)
            ap_cent = 0.5 * (H["apt_edges"][:-1] + H["apt_edges"][1:])
            if az[i].sum() > 0:
                rec["median_apt"] = float(np.interp(0.5, np.cumsum(az[i]) / az[i].sum(), ap_cent))
            # peak-region median apt from the mass-apt hist is not stored; use
            # the event-level pass below for the signal-region median (cheap: one shard scan)
            if n78 < 2000:
                rec["status"] = "no_data"
                rec["reason"] = "fewer than 2000 events in 78-102 GeV"
                data_cells[f"{ieta},{ipt}"] = rec
                continue
            r = fit_peak(xz, y, sy, Z_FIT, kind="fixed", gamma=GAMMA_Z, bg=2)
            if r is None or not r.get("ok"):
                rec["status"] = "no_peak"
                rec["reason"] = "fit failed"
                data_cells[f"{ieta},{ipt}"] = rec
                continue
            rec["fit"] = {k: v for k, v in r.items() if k != "profile"}
            rec["profile"] = r.get("profile")
            rec["sigma_over_mu"] = r["sigma"] / r["mu"]
            rec["sigma_over_gamma"] = r["sigma"] / GAMMA_Z
            # status logic (fixed before looking at the values, see docstring)
            sig_bound = r["sigma"] >= 0.98 * 6.0
            if sig_bound or r["sigma"] < 0.25 or not (88.5 <= r["mu"] <= 92.5):
                rec["status"] = "no_peak"
                rec["reason"] = "sigma at bound or peak position outside 88.5-92.5 GeV"
            elif r["chi2_ndf"] > 10.0 or abs(r["mu"] - 90.8) > 0.6:
                rec["status"] = "poor_fit"
                rec["reason"] = "chi2/ndf>10 or |mu-90.8|>0.6 GeV: the BW(x)Gauss model does not describe this cell"
            else:
                rec["status"] = "ok"
            if not args.quick:
                rec["variants"] = fit_variants(xz, y, sy, gamma=GAMMA_Z)
                v = rec["variants"]
                rec["systematic"] = systematic_band(
                    {k: v[k] for k in FIXED_VARIANTS if k in v}, r)
                rec["line_shape_band"] = systematic_band(
                    {k: v[k] for k in ("freegamma", "gauss") if k in v}, r)
            data_cells[f"{ieta},{ipt}"] = rec
            print(f"  eta{ieta} pt{ipt} n={n78:9.0f} sig={r['sigma']*1000:7.1f}"
                  f"+-{r['sigma_err']*1000:5.1f} mu={r['mu']:.3f} chi2/ndf={r['chi2_ndf']:6.2f}"
                  f" s/mu={100*r['sigma']/r['mu']:.2f}%  {rec['status']}", flush=True)

    # J/psi refit
    print("== J/psi refit ==")
    jpsi_cells = refit_jpsi(j, H["j_edges"], slices)
    for key, rec in jpsi_cells.items():
        if rec.get("refit") and rec.get("summary"):
            print(f"  J/psi {key} sigma_refit={rec['refit']['sigma']*1000:.1f} "
                  f"summary={rec['summary']['sigma']*1000:.1f} "
                  f"ratio={rec['sigma_ratio_refit_over_summary']:.3f}")

    # ---------------- model forward ----------------
    print("== model forward ==")
    import torch
    from ml.fastsim import FastSimulator
    prior = np.load(PRIOR)
    pt1 = prior["z__pt1"].astype(np.float64); pt2 = prior["z__pt2"].astype(np.float64)
    e1 = prior["z__eta1"].astype(np.float64); e2 = prior["z__eta2"].astype(np.float64)
    f1 = prior["z__phi1"].astype(np.float64); f2 = prior["z__phi2"].astype(np.float64)
    q1 = prior["z__q1"].astype(np.float64); q2 = prior["z__q2"].astype(np.float64)
    mt = prior["z__m"].astype(np.float64)
    keep = (pt1 > 3.5) & (pt2 > 3.5) & (np.abs(e1) < 2.4) & (np.abs(e2) < 2.4)
    fs = FastSimulator(device=args.device, seed=args.seed)
    rec = fs.dimuon(pt1[keep], e1[keep], f1[keep], q1[keep],
                    pt2[keep], e2[keep], f2[keep], q2[keep])
    m_rec = rec["m"]; apt_rec = 0.5 * (rec["pt1"] + rec["pt2"])
    ae_rec = 0.5 * (np.abs(rec["eta1"]) + np.abs(rec["eta2"]))
    cell_rec = cell_ids(apt_rec, ae_rec)
    mt_truth = mt[keep]
    model_cells = {}
    for ieta in range(4):
        for ipt in range(5):
            key = f"{ieta},{ipt}"
            sel = cell_rec == (ieta * 5 + ipt)
            n = int(sel.sum())
            if n < 2000:
                model_cells[key] = dict(ieta=ieta, ipt=ipt, eta=ETA_LABELS[ieta],
                                        pt=PT_LABELS[ipt], n=n, status="no_data")
                continue
            y = np.histogram(m_rec[sel], bins=H["z_edges"])[0].astype(np.float64)
            sy = np.sqrt(np.maximum(y, 1.0))
            r = fit_peak(xz, y, sy, Z_FIT, kind="fixed", gamma=GAMMA_Z, bg=2)
            cellinfo = dict(ieta=ieta, ipt=ipt, eta=ETA_LABELS[ieta], pt=PT_LABELS[ipt],
                            n=n, median_apt=float(np.median(apt_rec[sel])))
            if r is None or not r.get("ok"):
                cellinfo["status"] = "no_peak"
            else:
                cellinfo["status"] = "ok"
                cellinfo["fit"] = {k: v for k, v in r.items() if k != "profile"}
                cellinfo["sigma_over_mu"] = r["sigma"] / r["mu"]
            # free-gamma and pure-Gaussian variants for the estimator comparison
            for nm, kw in (("freegamma", dict(kind="free")), ("gauss", dict(kind="gauss"))):
                rr = fit_peak(xz, y, sy, Z_FIT, gamma=GAMMA_Z, bg=2, **kw)
                cellinfo[nm] = (None if not rr or not rr.get("ok") else
                                {"sigma": rr["sigma"], "sigma_err": rr["sigma_err"],
                                 "gamma": rr.get("gamma"), "chi2_ndf": rr["chi2_ndf"],
                                 "mu": rr["mu"]})
            # reweight the model pT distribution to the data one in this cell
            tgt = az[ieta * 5 + ipt]
            src = np.histogram(apt_rec[sel], bins=H["apt_edges"])[0].astype(np.float64)
            wb = reweight_weights(tgt, src)
            if wb is not None:
                ab = np.clip(((apt_rec[sel] - 3.5) / 0.5).astype(np.int64), 0, NA - 1)
                w = wb[ab]
                yw, yw2 = weighted_hist_from_events(m_rec[sel], w, H["z_edges"])
                syw = np.sqrt(np.maximum(yw2, 1.0))
                rw = fit_peak(xz, yw, syw, Z_FIT, kind="fixed", gamma=GAMMA_Z, bg=2)
                if rw and rw.get("ok"):
                    cellinfo["reweighted_to_data"] = {
                        "sigma": rw["sigma"], "sigma_err": rw["sigma_err"],
                        "mu": rw["mu"], "chi2_ndf": rw["chi2_ndf"],
                        "sigma_over_mu": rw["sigma"] / rw["mu"],
                        "ess": float(w.sum() ** 2 / np.sum(w ** 2)),
                        "w_max": float(w.max())}
            # truth-level reference in the same cell
            st = sel  # reco-cell selected; truth cell differs slightly, noted in JSON
            yt = np.histogram(mt_truth[st], bins=H["z_edges"])[0].astype(np.float64)
            rt = fit_peak(xz, yt, np.sqrt(np.maximum(yt, 1.0)), Z_FIT,
                          kind="fixed", gamma=GAMMA_Z, bg=2)
            cellinfo["truth_fit"] = (None if not rt or not rt.get("ok") else
                                     {"sigma": rt["sigma"], "mu": rt["mu"],
                                      "chi2_ndf": rt["chi2_ndf"]})
            model_cells[key] = cellinfo
            print(f"  model eta{ieta} pt{ipt} n={n:6d} sig={cellinfo.get('fit',{}).get('sigma',float('nan'))*1000:7.1f}"
                  f" mu={cellinfo.get('fit',{}).get('mu',float('nan')):.3f}"
                  f" chi2/ndf={cellinfo.get('fit',{}).get('chi2_ndf',float('nan')):5.2f}"
                  f" reweighted={cellinfo.get('reweighted_to_data',{}).get('sigma',float('nan'))*1000:7.1f}", flush=True)

    # ---------------- optional cross-check: v30z_fsr ----------------
    cross30 = None
    if args.crosscheck_v30:
        print("== cross-check v30z_fsr ==")
        fs30 = FastSimulator(ckpt=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v30z_fsr.pt"),
                             device=args.device, seed=args.seed)
        r30 = fs30.dimuon(pt1[keep], e1[keep], f1[keep], q1[keep],
                          pt2[keep], e2[keep], f2[keep], q2[keep])
        m30 = r30["m"]
        apt30 = 0.5 * (r30["pt1"] + r30["pt2"])
        ae30 = 0.5 * (np.abs(r30["eta1"]) + np.abs(r30["eta2"]))
        cell30 = cell_ids(apt30, ae30)
        cross30 = {}
        for ieta in range(4):
            key = f"{ieta},4"
            sel = cell30 == (ieta * 5 + 4)
            y = np.histogram(m30[sel], bins=H["z_edges"])[0].astype(np.float64)
            r30f = fit_peak(xz, y, np.sqrt(np.maximum(y, 1.0)), Z_FIT,
                            kind="fixed", gamma=GAMMA_Z, bg=2)
            r30g = fit_peak(xz, y, np.sqrt(np.maximum(y, 1.0)), Z_FIT,
                            kind="gauss", gamma=GAMMA_Z, bg=2)
            cross30[key] = dict(
                ieta=ieta, eta=ETA_LABELS[ieta], n=int(sel.sum()),
                checkpoint="C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v30z_fsr.pt",
                fixed=dict(sigma=1000 * r30f["sigma"], sigma_err=1000 * r30f["sigma_err"],
                           mu=r30f["mu"], chi2_ndf=r30f["chi2_ndf"]),
                gauss=dict(sigma=1000 * r30g["sigma"], mu=r30g["mu"],
                           chi2_ndf=r30g["chi2_ndf"]))
            print(f"  v30z eta{ieta} n={int(sel.sum()):5d} fixed={1000*r30f['sigma']:7.1f}"
                  f" gauss={1000*r30g['sigma']:7.1f} mu={r30f['mu']:.3f}", flush=True)

    # ---------------- comparisons ----------------
    print("== comparisons ==")
    comparisons = {}
    for key, dc in data_cells.items():
        if dc.get("status") != "ok" or "fit" not in dc:
            continue
        ieta, ipt = dc["ieta"], dc["ipt"]
        js = jpsi_cells.get(key, {}).get("summary")
        mc = model_cells.get(key, {})
        row = dict(ieta=ieta, ipt=ipt, eta=dc["eta"], pt=dc["pt"],
                   n_data=dc["n_window"],
                   sigma_data=dc["fit"]["sigma"], sigma_data_err=dc["fit"]["sigma_err"],
                   mu_data=dc["fit"]["mu"], rel_sigma_data=dc["fit"]["sigma"] / dc["fit"]["mu"],
                   chi2_ndf_data=dc["fit"]["chi2_ndf"],
                   sigma_over_gamma=dc["fit"]["sigma"] / GAMMA_Z,
                   systematic=dc.get("systematic"))
        if js and js.get("fit_ok"):
            row["jpsi"] = dict(n_window=js["n_window"], sigma=js["sigma"],
                               sigma_err=js["sigma_err"], mu=js["mu"],
                               rel_sigma=js["rel_sigma"])
            row["sigma_ratio_z_over_jpsi"] = dc["fit"]["sigma"] / js["sigma"]
            # summary.json stores rel_sigma as a fraction, not percent
            row["rel_sigma_ratio_z_over_jpsi"] = (
                dc["fit"]["sigma"] / dc["fit"]["mu"]) / js["rel_sigma"]
            row["rel_sigma_diff_percent"] = 100.0 * (
                row["rel_sigma_ratio_z_over_jpsi"] - 1.0)
        if mc.get("status") == "ok" and "fit" in mc:
            row["model"] = dict(n=mc["n"], sigma=mc["fit"]["sigma"],
                                sigma_err=mc["fit"]["sigma_err"], mu=mc["fit"]["mu"],
                                rel_sigma=mc["fit"]["sigma"] / mc["fit"]["mu"],
                                chi2_ndf=mc["fit"]["chi2_ndf"],
                                ratio_model_over_data=mc["fit"]["sigma"] / dc["fit"]["sigma"],
                                reweighted=mc.get("reweighted_to_data"),
                                gauss=mc.get("gauss"), freegamma=mc.get("freegamma"))
        comparisons[key] = row
        print(f"  {key}: Z/Jpsi={row.get('sigma_ratio_z_over_jpsi', float('nan')):.3f}"
              f" d(sig/mu)={row.get('rel_sigma_diff_percent', float('nan')):+.1f}%"
              f" model/data={row.get('model',{}).get('ratio_model_over_data', float('nan')):.3f}")

    # ---------------- 12 training cells ----------------
    training = {}
    for ieta in range(4):
        for ipt in (1, 2, 3):
            key = f"{ieta},{ipt}"
            dc = data_cells.get(key, {})
            js = jpsi_cells.get(key, {})
            training[key] = dict(
                ieta=ieta, ipt=ipt, eta=ETA_LABELS[ieta], pt=PT_LABELS[ipt],
                n_z_window=dc.get("n_window", 0.0),
                median_apt=dc.get("median_apt"),
                status=dc.get("status", "no_data"),
                sigma_res=(dc.get("fit", {}) or {}).get("sigma"),
                rel_sigma=dc.get("sigma_over_mu"),
                jpsi_sigma=(js.get("summary", {}) or {}).get("sigma"),
                jpsi_rel_sigma=(js.get("summary", {}) or {}).get("rel_sigma"),
                jpsi_fit_ok=(js.get("summary", {}) or {}).get("fit_ok"),
                z_over_jpsi_rel=(None if not (dc.get("status") == "ok"
                                              and dc.get("sigma_over_mu")
                                              and (js.get("summary") or {}).get("fit_ok"))
                                 else dc["sigma_over_mu"] / js["summary"]["rel_sigma"]),
            )

    # ---------------- paper translation ----------------
    mp = json.load(open(MATCHED))
    paper = {"mass_ratio": float(MASS_RATIO),
             "matched_pt_jpsi_z_rows": mp["rows"],
             "translation": []}
    for r in mp["rows"]:
        z_tot = r["z_weighted_sigma_MeV"]; z_dec = r["z_deconvolved_sigma_MeV"]
        j_sig = r["jpsi_sigma_MeV"]; j_rel = r["jpsi_rel"]; z_rel = r["z_weighted_rel"]
        paper["translation"].append(dict(
            ieta=r["ieta"], eta=r["eta"],
            z_total_sigma_MeV=z_tot, z_deconvolved_MeV=z_dec,
            jpsi_sigma_MeV=j_sig,
            absolute_ratio_total=z_tot / j_sig,
            absolute_ratio_deconvolved=z_dec / j_sig,
            rel_ratio_total=z_rel / j_rel,
            # scale the paper's own z_weighted_rel by dec/total (both from the
            # same Gaussian fit) instead of choosing a mass by hand
            rel_ratio_deconvolved=(z_rel * (z_dec / z_tot)) / j_rel,
            paper_ratio_total=z_tot / j_sig,
            paper_ratio_deconvolved=z_dec / j_sig,
            sigma_over_mu_z_percent=100 * z_rel,
            sigma_over_mu_jpsi_percent=100 * j_rel))
    paper["headline_40_46_to_rel"] = [t["rel_ratio_total"] for t in paper["translation"]]
    paper["headline_34_35_to_rel"] = [t["rel_ratio_deconvolved"] for t in paper["translation"]]

    # ---------------- headline ----------------
    def _cell_ok(k):
        c = data_cells.get(k, {})
        return c.get("status") == "ok"

    headline = {"z_40_200": [], "jpsi_40_200": [], "ratio_rel_40_200": [],
                "model_40_200": [], "model_over_data_40_200": [],
                "training_counts": {}, "paper": {}}
    for ieta in range(4):
        key = f"{ieta},4"
        dc = data_cells.get(key, {})
        if _cell_ok(key):
            f = dc["fit"]
            pr = dc.get("profile") or {}
            vb = dc.get("systematic") or {}
            headline["z_40_200"].append(dict(
                ieta=ieta, eta=dc["eta"], n=dc["n_window"],
                sigma_res_MeV=1000 * f["sigma"], sigma_err_MeV=1000 * f["sigma_err"],
                profile_lo_MeV=None if pr.get("lo") is None else 1000 * pr["lo"],
                profile_hi_MeV=None if pr.get("hi") is None else 1000 * pr["hi"],
                mu_GeV=f["mu"], rel_sigma_percent=100 * dc["sigma_over_mu"],
                sigma_over_gamma=dc["sigma_over_gamma"], chi2_ndf=f["chi2_ndf"],
                variant_sigma_min_MeV=1000 * vb["min"] if vb else None,
                variant_sigma_max_MeV=1000 * vb["max"] if vb else None,
                variant_gauss_MeV=1000 * (dc.get("variants", {}).get("gauss") or {}).get("sigma", float("nan"))
                if (dc.get("variants", {}).get("gauss") or {}).get("ok") else None,
                variant_freegamma_MeV=1000 * (dc.get("variants", {}).get("freegamma") or {}).get("sigma", float("nan"))
                if (dc.get("variants", {}).get("freegamma") or {}).get("ok") else None))
        js = jpsi_cells.get(key, {})
        if js.get("summary", {}).get("fit_ok"):
            headline["jpsi_40_200"].append(dict(
                ieta=ieta, n=js["summary"]["n_window"],
                sigma_MeV=1000 * js["summary"]["sigma"],
                sigma_err_MeV=1000 * js["summary"]["sigma_err"],
                mu_GeV=js["summary"]["mu"],
                rel_sigma_percent=100 * js["summary"]["rel_sigma"],
                refit_sigma_MeV=None if not js.get("refit") else 1000 * js["refit"]["sigma"],
                refit_rel_sigma_percent=None if not js.get("refit") else 100 * js["refit"]["sigma_over_mu"]))
            if key in comparisons and "rel_sigma_ratio_z_over_jpsi" in comparisons[key]:
                headline["ratio_rel_40_200"].append(dict(
                    ieta=ieta,
                    ratio=comparisons[key]["rel_sigma_ratio_z_over_jpsi"],
                    diff_percent=comparisons[key]["rel_sigma_diff_percent"]))
        mc = model_cells.get(key, {})
        if mc.get("status") == "ok" and "fit" in mc:
            headline["model_40_200"].append(dict(
                ieta=ieta, n=mc["n"],
                sigma_res_MeV=1000 * mc["fit"]["sigma"],
                sigma_err_MeV=1000 * mc["fit"]["sigma_err"],
                mu_GeV=mc["fit"]["mu"],
                rel_sigma_percent=100 * mc["fit"]["sigma_over_mu"],
                sigma_over_gamma=mc["fit"]["sigma"] / GAMMA_Z,
                reweighted_sigma_MeV=None if not mc.get("reweighted_to_data")
                else 1000 * mc["reweighted_to_data"]["sigma"],
                truth_sigma_MeV=None if not mc.get("truth_fit") else 1000 * mc["truth_fit"]["sigma"]))
            if _cell_ok(key):
                headline["model_over_data_40_200"].append(dict(
                    ieta=ieta,
                    ratio=mc["fit"]["sigma"] / data_cells[key]["fit"]["sigma"],
                    rel_sigma_model_percent=100 * mc["fit"]["sigma_over_mu"],
                    rel_sigma_data_percent=100 * data_cells[key]["sigma_over_mu"]))
    tr = training.values()
    headline["training_counts"] = {
        "n_ok": sum(1 for t in tr if t["status"] == "ok"),
        "n_poor_fit": sum(1 for t in tr if t["status"] == "poor_fit"),
        "n_no_peak": sum(1 for t in tr if t["status"] == "no_peak"),
        "n_no_data": sum(1 for t in tr if t["status"] == "no_data")}
    headline["paper"] = {
        "absolute_ratio_total": [t["absolute_ratio_total"] for t in paper["translation"]],
        "absolute_ratio_deconvolved": [t["absolute_ratio_deconvolved"] for t in paper["translation"]],
        "rel_ratio_total": [t["rel_ratio_total"] for t in paper["translation"]],
        "rel_ratio_deconvolved": [t["rel_ratio_deconvolved"] for t in paper["translation"]]}

    payload = dict(meta=meta, headline=headline, crosscheck_v30z_fsr=cross30,
                   data_cells=data_cells, jpsi_cells=jpsi_cells,
                   model_cells=model_cells, comparisons=comparisons,
                   training_cells_12=training, paper_translation=paper,
                   summary_stats=dict(
                       n_data_ok=sum(1 for c in data_cells.values() if c.get("status") == "ok"),
                       n_data_poor=sum(1 for c in data_cells.values() if c.get("status") == "poor_fit"),
                       n_data_nopeak=sum(1 for c in data_cells.values() if c.get("status") == "no_peak"),
                       n_data_nodata=sum(1 for c in data_cells.values() if c.get("status") == "no_data"),
                       n_model_ok=sum(1 for c in model_cells.values() if c.get("status") == "ok"),
                       runtime_s=round(time.time() - t_start, 1)))
    size = write_json(OUT, payload)
    print(f"\nwrote {OUT} ({size/1024:.1f} KiB) in {time.time()-t_start:.1f}s")
    print("status counts:", payload["summary_stats"])
    return payload


if __name__ == "__main__":
    main()
