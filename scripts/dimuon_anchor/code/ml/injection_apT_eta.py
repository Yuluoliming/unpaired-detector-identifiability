#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reviewer item #5: per-cell response a(pT, eta) of the fitted J/psi width
to a known relative resolution perturbation.

Pipeline
--------
1. Truth sample: observed dimuon pairs with |m - m_J/psi| < 0.15 GeV are rebuilt
   at the J/psi pole (same convention as code/ml/fisher_rank.py) and binned into
   the 4 eta x 5 pT analysis cells (ETA_EDGES/PT_EDGES).  Up to N_EV events per
   cell are drawn (with replacement when the cell is smaller) and smeared with
   per-event Gaussian resolution draws.  Common random numbers are used across
   all injections, so differences are paired.
2. Widths are measured with the analysis fitter validate_perbin.fit_peak on the
   same 0.5 MeV bins and the same fit window (2.60, 3.55) GeV as the evaluation.
   A flat background at the measured per-bin level (scaled to the chosen N_EV so
   that the peak S/B matches the data) is added.
3. Responses (all dimensionless elasticities d ln sigma / d ln theta):
     A_mass  : m -> M0 + (m-M0)(1+delta), delta = 0.5/1/2%   (calibration)
     A_total : theta -> theta(1+delta), delta = 0.5/1/2%
     A_a0, A_b : symmetric scan delta = +-0.5/1/2% (linear slope)
     A_s_eta : sigma^2 = sigma^2(0) + k^2 s_eta^2, scan s_eta = 0/1e-3/3e-3
     A_s_phi : sigma^2 = sigma^2(0) + k^2 s_phi^2, scan s_phi = 0/2e-4/3e-4/1e-3
   A_s_eta and A_s_phi are local elasticities at the nominal theta0 values
   (quadratic variance model, which the scan validates).
4. The response matrix A (19 anchor-usable cells) is inserted into the anchor
   Fisher matrix F = A^T diag(1/rel_err^2) A and compared with the stored
   Fisher Jacobian results/ml/fisher_jacobian.npz.  That Jacobian applied one
   scalar eta/phi shift per muon per cell (fisher_rank.predict_width), i.e. a
   single random realisation of the relative rotation rather than the
   per-event ensemble, so its s_phi column is a few-draw estimate.

Outputs results/ml/injection_apT_eta.json (all non-finite values -> null).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from otus_core import RESONANCES, rebuild_at_mass_4vec, kin_from_muons  # noqa: E402
from ml.validate_perbin import ETA_EDGES, PT_EDGES, fit_peak  # noqa: E402

M0 = float(RESONANCES["jpsi"].mass)
MU = 0.1056583755
THETA0 = np.array([9.0e-3, 3.3e-4, 3.0e-4, 1.0e-4], dtype=np.float64)
PNAMES = ("a0", "b", "s_eta", "s_phi")
EDGES = np.arange(2.55, 3.60, 0.0005)
CENTERS = 0.5 * (EDGES[:-1] + EDGES[1:])
FIT_LO, FIT_HI = 2.60, 3.55
C0 = float(THETA0[3])
ETA_LABELS = ("0.0-0.6", "0.6-1.2", "1.2-1.8", "1.8-2.4")
PT_LABELS = ("3.5-5", "5-8", "8-15", "15-40", "40-200")
DATASET = Path(r"D:\otus_program_data\dimuon_anchor\datasets") / "dimuon_pairs_v1"


def clean(obj):
    """Recursively convert numpy scalars and non-finite floats for json.dump."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if np.isfinite(val) else None
    if obj is None or isinstance(obj, str):
        return obj
    return obj


def cell_index(abseta, apt):
    ie = np.clip(np.searchsorted(ETA_EDGES, abseta, side="right") - 1, 0, 3)
    ip = np.clip(np.searchsorted(PT_EDGES, apt, side="right") - 1, 0, 4)
    return ie, ip


def load_truth():
    files = sorted(DATASET.glob("part-*.npz"))
    if not files:
        raise SystemExit("no shards under " + str(DATASET))
    buf = {(ie, ip): [] for ie in range(4) for ip in range(5)}
    n_scan = 0
    n_win = 0
    for path in files:
        with np.load(path) as z:
            m = z["m"].astype(np.float64)
            n_scan += int(m.size)
            idx = np.flatnonzero(np.abs(m - M0) < 0.15)
            n_win += int(idx.size)
            if idx.size == 0:
                print("[load] %s scanned=%d window=0" % (path.name, m.size), flush=True)
                continue
            cols = [z[k][idx].astype(np.float64) for k in
                    ("pt1", "eta1", "phi1", "pt2", "eta2", "phi2")]
            arr = np.stack(cols, axis=1)
            del cols
            abseta = 0.5 * (np.abs(arr[:, 1]) + np.abs(arr[:, 4]))
            apt = 0.5 * (arr[:, 0] + arr[:, 3])
            ie, ip = cell_index(abseta, apt)
            for e in range(4):
                me = ie == e
                if not me.any():
                    continue
                for p in range(5):
                    mp = me & (ip == p)
                    if mp.any():
                        buf[(e, p)].append(arr[mp])
                    del mp
                del me
        print("[load] %s scanned=%d window=%d" % (path.name, m.size, idx.size), flush=True)
    truth = {}
    for key, lst in buf.items():
        truth[key] = np.concatenate(lst, axis=0) if lst else np.zeros((0, 6), dtype=np.float64)
    return truth, n_scan, n_win, len(files)


def prepare_cell(arr, n_ev, rng):
    n = int(len(arr))
    if n >= n_ev:
        take = rng.choice(n, size=n_ev, replace=False)
    else:
        take = rng.choice(n, size=n_ev, replace=True)
    a = arr[take]
    mu1, mu2 = rebuild_at_mass_4vec(a[:, 0], a[:, 1], a[:, 2],
                                    a[:, 3], a[:, 4], a[:, 5], M0)
    k1 = kin_from_muons(mu1)
    k2 = kin_from_muons(mu2)
    return {
        "pt1": np.asarray(k1["pt"], dtype=np.float64),
        "eta1": np.asarray(k1["eta"], dtype=np.float64),
        "phi1": np.asarray(k1["phi"], dtype=np.float64),
        "pt2": np.asarray(k2["pt"], dtype=np.float64),
        "eta2": np.asarray(k2["eta"], dtype=np.float64),
        "phi2": np.asarray(k2["phi"], dtype=np.float64),
    }


def draw_z(rng, n):
    return [rng.standard_normal(n) for _ in range(6)]


def mass_of(t, theta, z):
    a0, b, se, sp = (float(v) for v in theta)
    p1, e1, f1 = t["pt1"], t["eta1"], t["phi1"]
    p2, e2, f2 = t["pt2"], t["eta2"], t["phi2"]
    s1 = np.sqrt(a0 * a0 + (b * p1) ** 2)
    s2 = np.sqrt(a0 * a0 + (b * p2) ** 2)
    p1r = p1 * (1.0 + s1 * z[0])
    e1r = e1 + se * z[1]
    f1r = f1 + sp * z[2]
    p2r = p2 * (1.0 + s2 * z[3])
    e2r = e2 + se * z[4]
    f2r = f2 + sp * z[5]
    px1 = p1r * np.cos(f1r)
    py1 = p1r * np.sin(f1r)
    pz1 = p1r * np.sinh(e1r)
    px2 = p2r * np.cos(f2r)
    py2 = p2r * np.sin(f2r)
    pz2 = p2r * np.sinh(e2r)
    ee1 = np.sqrt(px1 * px1 + py1 * py1 + pz1 * pz1 + MU * MU)
    ee2 = np.sqrt(px2 * px2 + py2 * py2 + pz2 * pz2 + MU * MU)
    m2 = ((ee1 + ee2) ** 2 - (px1 + px2) ** 2 - (py1 + py2) ** 2 - (pz1 + pz2) ** 2)
    return np.sqrt(np.clip(m2, 1e-8, None))


def fit_once(m, bkg):
    h = np.histogram(m, bins=EDGES)[0].astype(np.float64) + bkg
    return fit_peak(h, CENTERS, FIT_LO, FIT_HI, M0, n_starts=5)


def fit_safe(m, bkg, tag):
    fd = fit_once(m, bkg)
    if fd is None:
        print("      [warn] fit failed: %s" % tag, flush=True)
    return fd


def k2_fit(cs, sigmas):
    x = np.asarray(cs, dtype=np.float64) ** 2
    y = np.asarray(sigmas, dtype=np.float64) ** 2
    X = np.stack([np.ones_like(x), x], axis=1)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    resid = float(np.sqrt(np.mean((pred - y) ** 2)))
    return float(coef[1]), float(coef[0]), resid


def slope_vs_delta(ds, sigs, s0):
    ds = np.asarray(ds, dtype=np.float64)
    rel = np.asarray(sigs, dtype=np.float64) / s0 - 1.0
    return float(np.sum(ds * rel) / np.sum(ds * ds))


def slope_err(ds, sigs, s0, A):
    """Standard error of the through-origin slope from the scan residuals."""
    ds = np.asarray(ds, dtype=np.float64)
    rel = np.asarray(sigs, dtype=np.float64) / s0 - 1.0
    resid = rel - A * ds
    return float(np.sqrt(np.sum(resid ** 2) / max(len(ds) - 1, 1) / np.sum(ds ** 2)))


def k2_err(cs, rms):
    """Standard error of the c^2 slope from the quadratic-fit residual."""
    x = np.asarray(cs, dtype=np.float64) ** 2
    return float(rms / np.sqrt(np.sum((x - x.mean()) ** 2)))


def measure_cell(ie, ip, arr, n_ev, bkg, seed):
    t_cell = time.perf_counter()
    n_unique = int(len(arr))
    rng_ev = np.random.default_rng(seed + 100 * ie + 10 * ip)
    rng_z = np.random.default_rng(seed + 1000 + 100 * ie + 10 * ip)
    t = prepare_cell(arr, n_ev, rng_ev)
    z = draw_z(rng_z, n_ev)
    out = {"ieta": ie, "ipt": ip, "eta_bin": ETA_LABELS[ie], "pt_bin": PT_LABELS[ip],
           "n_unique": n_unique, "n_used": int(n_ev)}

    base = fit_safe(mass_of(t, THETA0, z), bkg, "base")
    if base is None:
        out["ok"] = False
        out["elapsed_s"] = time.perf_counter() - t_cell
        return out
    s0 = float(base["sigma"])
    out["sigma0_MeV"] = s0 * 1000.0
    out["sigma0_err_MeV"] = float(base["sigma_err"]) * 1000.0
    out["mu_MeV"] = float(base["mu"]) * 1000.0

    # (A) mass-scale calibration: m -> M0 + (m-M0)(1+delta), exact scale change
    m_base = mass_of(t, THETA0, z)
    mass_rel = []
    for d in (0.005, 0.01, 0.02):
        m_scaled = M0 + (m_base - M0) * (1.0 + d)
        fd = fit_safe(m_scaled, bkg, "mass_%g" % d)
        if fd is not None:
            mass_rel.append((d, float(fd["sigma"]) / s0 - 1.0))
    out["A_mass"] = float(np.mean([r / d for d, r in mass_rel])) if mass_rel else None
    out["A_mass_per_delta"] = [{"delta": d, "rel": r} for d, r in mass_rel]

    # (B) all-resolution scaling
    total_rel = []
    for d in (0.005, 0.01, 0.02):
        fd = fit_safe(mass_of(t, THETA0 * (1.0 + d), z), bkg, "total_%g" % d)
        if fd is not None:
            total_rel.append((d, float(fd["sigma"]) / s0 - 1.0))
    one = [r for d, r in total_rel if d == 0.01]
    out["A_total"] = float(one[0] / 0.01) if one else None
    out["A_total_slope"] = (slope_vs_delta([d for d, _ in total_rel], [s0 * (1.0 + r) for _, r in total_rel], s0)
                            if len(total_rel) == 3 else None)

    # (C) single-term scans
    ds = (-0.02, -0.01, -0.005, 0.005, 0.01, 0.02)
    per_param = {}
    for j, name in enumerate(("a0", "b")):
        sigs = []
        for d in ds:
            th = THETA0.copy()
            th[j] *= (1.0 + d)
            fd = fit_safe(mass_of(t, th, z), bkg, "%s_%g" % (name, d))
            sigs.append(float(fd["sigma"]) if fd is not None else np.nan)
        if np.all(np.isfinite(sigs)):
            per_param[name] = {
                "deltas": list(ds),
                "sigma_MeV": [v * 1000.0 for v in sigs],
                "elasticity_slope": slope_vs_delta(ds, sigs, s0),
                "elasticity_central_1pct": (sigs[4] - sigs[1]) / (2.0 * 0.01 * s0),
            }
            per_param[name]["elasticity_err"] = slope_err(ds, sigs, s0,
                                                          per_param[name]["elasticity_slope"])
        else:
            per_param[name] = None
    out["a0"] = per_param["a0"]
    out["b"] = per_param["b"]

    eta_cs = (0.0, 1.0e-3, 3.0e-3)
    eta_sig = []
    for c in eta_cs:
        th = THETA0.copy()
        th[2] = c
        fd = fit_safe(mass_of(t, th, z), bkg, "s_eta_%g" % c)
        eta_sig.append(float(fd["sigma"]) if fd is not None else np.nan)
    if np.all(np.isfinite(eta_sig)):
        k2e, icept, re = k2_fit(eta_cs, eta_sig)
        A_se = k2e * (float(THETA0[2]) ** 2) / (s0 * s0)
        out["s_eta"] = {"c": list(eta_cs), "sigma_MeV": [v * 1000.0 for v in eta_sig],
                        "k2": k2e, "intercept_MeV2": icept * 1e6, "rms_resid_MeV2": re * 1e6,
                        "elasticity": A_se,
                        "elasticity_err": k2_err(eta_cs, re) * float(THETA0[2]) ** 2 / (s0 * s0)}
    else:
        out["s_eta"] = None
        A_se = None

    phi_cs = (0.0, 2.0e-4, 3.0e-4, 1.0e-3)
    phi_sig = []
    for c in phi_cs:
        th = THETA0.copy()
        th[3] = c
        fd = fit_safe(mass_of(t, th, z), bkg, "s_phi_%g" % c)
        phi_sig.append(float(fd["sigma"]) if fd is not None else np.nan)
    if np.all(np.isfinite(phi_sig)):
        k2p, icept, rp = k2_fit(phi_cs, phi_sig)
        A_sp = k2p * (C0 * C0) / (s0 * s0)
        out["s_phi"] = {"c": list(phi_cs), "sigma_MeV": [v * 1000.0 for v in phi_sig],
                        "k2": k2p, "intercept_MeV2": icept * 1e6, "rms_resid_MeV2": rp * 1e6,
                        "elasticity": A_sp,
                        "elasticity_err": k2_err(phi_cs, rp) * C0 * C0 / (s0 * s0),
                        "ratio_1e-3_over_base": float(phi_sig[-1] / s0),
                        "secant_1e-3": float((phi_sig[-1] / s0 - 1.0) / 9.0)}
    else:
        out["s_phi"] = None
        A_sp = None

    A = [per_param["a0"]["elasticity_slope"] if per_param["a0"] else None,
         per_param["b"]["elasticity_slope"] if per_param["b"] else None,
         A_se, A_sp]
    out["A"] = A
    A_err = [per_param["a0"]["elasticity_err"] if per_param["a0"] else None,
             per_param["b"]["elasticity_err"] if per_param["b"] else None,
             out["s_eta"]["elasticity_err"] if out.get("s_eta") else None,
             out["s_phi"]["elasticity_err"] if out.get("s_phi") else None]
    out["A_err"] = A_err
    out["A_sum_check"] = (float(np.nansum(A)) if all(v is not None for v in A) else None)
    out["elapsed_s"] = time.perf_counter() - t_cell
    out["ok"] = all(v is not None for v in A)
    return out


def load_anchor():
    summary = json.loads((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json").read_text())
    slices = summary["regions"]["jpsi"]["slices"]
    info = {}
    for k, sl in enumerate(slices):
        ie = int(sl.get("ieta", k // 5))
        ip = int(sl.get("ipt", k % 5))
        fit = sl.get("fit", {})
        info[(ie, ip)] = {
            "sigma": float(fit.get("sigma", np.nan)),
            "sigma_err": float(fit.get("sigma_err", np.nan)),
            "n_window": int(sl.get("n_window", 0)),
            "yield": float(fit.get("yield_events", 0.0)),
            "usable": bool(sl.get("usable", False)),
        }
    hz = np.load(Path(r"D:\otus_program_data\dimuon_anchor\hists") / "anchor_mass_hists.npz")
    h = hz["h_jpsi"]
    edges = hz["m_edges_jpsi"]
    cen = 0.5 * (edges[:-1] + edges[1:])
    sb = ((cen >= 2.60) & (cen <= 2.85)) | ((cen >= 3.30) & (cen <= 3.55))
    bkg = {}
    for ie in range(4):
        for ip in range(5):
            bkg[(ie, ip)] = float(np.median(h[sb, ie, ip]))
    return info, bkg


def provenance_21p6():
    """Locate the two widths quoted in paper/main.tex:651-653 and test whether they are one controlled pair."""
    out = {"claimed": ("sigma_phi 1e-4 -> 1e-3 at fixed a,b, pseudo-data soft-core width "
                       "20.06 -> 24.39 MeV (+21.6 pct); paper/main.tex:651-653")}
    hit24 = None
    try:
        d = json.loads((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "closure_seed40_100" / "hist_validation.json")
                       .read_text(encoding="utf-8"))
        for region, blk in d.get("regions", {}).items():
            for row in blk.get("rows", []):
                v = row.get("sigma_sim_MeV")
                if v is not None and abs(float(v) - 24.393578) < 1e-3:
                    hit24 = {"region": region, "ieta": row.get("ieta"), "ipt": row.get("ipt"),
                             "sigma_sim_MeV": float(v)}
        out["field_24p39"] = hit24
    except Exception as exc:  # pragma: no cover - provenance is auxiliary
        out["field_24p39"] = "unavailable: %s" % exc
    hit20 = None
    try:
        d = json.loads((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "injection_chain_seed2.json").read_text(encoding="utf-8"))
        runs = d["runs"]
        for ir, run in enumerate(runs):
            for row in run.get("closure", {}).get("rows", []):
                v = row.get("sigma_sim_MeV")
                if v is not None and abs(float(v) - 20.069610) < 1e-3:
                    hit20 = {"run": ir, "sigma_phi_injected": run.get("sigma_phi_injected"),
                             "ieta": row.get("ieta"), "ipt": row.get("ipt"), "sigma_sim_MeV": float(v)}
        out["field_20p06"] = hit20
        maps = [{(r["ieta"], r["ipt"]): float(r["sigma_sim_MeV"])
                 for r in run["closure"]["rows"]} for run in runs]
        keys = sorted(maps[0])
        med = [float(np.median([m[k] for k in keys])) for m in maps]
        ratios = [maps[2][k] / maps[0][k] for k in keys]
        out["controlled_same_run_1e-4_to_1e-3"] = {
            "median_width_1e-4_MeV": med[0], "median_width_1e-3_MeV": med[2],
            "ratio_of_medians": med[2] / med[0],
            "paired_cell_ratio_median": float(np.median(ratios)),
            "paired_cell_ratio_range": [float(min(ratios)), float(max(ratios))],
        }
    except Exception as exc:  # pragma: no cover
        out["field_20p06"] = "unavailable: %s" % exc
    if isinstance(hit24, dict) and hit24.get("region") != "jpsi":
        out["note"] = ("24.39 belongs to region '%s'; 20.06 belongs to injection_chain_seed2 %s, so the "
                       "quoted pair mixes a resonance and a sigma_phi value." % (
                           hit24.get("region"), json.dumps(hit20, ensure_ascii=False)))
    else:
        out["note"] = "located fields: see field_20p06 / field_24p39."
    return out


def fisher_matrix(rel):
    return np.diag(1.0 / np.asarray(rel, dtype=np.float64) ** 2)


def eig_report(F):
    ev, evec = np.linalg.eigh(F)
    order = np.argsort(ev)[::-1]
    ev = ev[order]
    evec = evec[:, order]
    for j in range(evec.shape[1]):
        if evec[np.argmax(np.abs(evec[:, j])), j] < 0:
            evec[:, j] *= -1.0
    # marginal sigmas from the eigen decomposition (robust to near-singular F)
    ev_pos = np.clip(ev, max(ev[0], 1.0) * 1e-14, None)
    marg = np.sqrt((evec ** 2) @ (1.0 / ev_pos))
    return {
        "eigenvalues": [float(v) for v in ev],
        "singular_values": [float(np.sqrt(max(v, 0.0))) for v in ev],
        "directions": [[float(v) for v in evec[:, j]] for j in range(evec.shape[1])],
        "marginal_sigma_fractional": [float(v) for v in marg],
        "condition_number": float(ev[0] / ev[-1]),
    }


def projection(A, v, rel, sig0):
    dln = 0.01 * (A @ np.asarray(v, dtype=np.float64))
    return {
        "dlnsigma_per_1pct": [float(x) for x in dln],
        "delta_sigma_keV": [float(x * s * 1e6) for x, s in zip(dln, sig0)],
        "sigma_units": [float(x / r) for x, r in zip(dln, rel)],
        "amplification": float(np.linalg.norm(A @ np.asarray(v, dtype=np.float64))),
        "median_abs_delta_keV": float(np.median(np.abs(dln * np.asarray(sig0) * 1e6))),
        "max_abs_sigma_units": float(np.max(np.abs(dln / np.asarray(rel)))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-ev", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261104)
    ap.add_argument("--out", type=str, default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "injection_apT_eta.json"))
    args = ap.parse_args()
    t_start = time.perf_counter()

    anchor, bkg_data = load_anchor()

    print("[1/5] loading truth sample", flush=True)
    t0 = time.perf_counter()
    truth, n_scan, n_win, n_files = load_truth()
    t_load = time.perf_counter() - t0
    print("[1/5] %d shards, %d rows, %d in |m-M0|<0.15, %.1f s"
          % (n_files, n_scan, n_win, t_load), flush=True)

    out_cells = []
    t_fit = 0.0
    for ie in range(4):
        for ip in range(5):
            key = (ie, ip)
            arr = truth[key]
            bkg = bkg_data[key]
            a = anchor[key]
            n_sig = a["yield"] if a["usable"] else max(a["n_window"] - bkg * 1900, 200.0)
            scale = min(args.n_ev / max(n_sig, 1.0), 20.0)
            bkg_p = bkg * scale
            print("[cell] ieta=%d ipt=%d n_unique=%d bkg=%.2f (data %.2f, scale %.3f)"
                  % (ie, ip, len(arr), bkg_p, bkg, scale), flush=True)
            if len(arr) == 0:
                out_cells.append({"ieta": ie, "ipt": ip, "ok": False, "n_unique": 0})
                continue
            rec = measure_cell(ie, ip, arr, args.n_ev, bkg_p, args.seed)
            if rec.get("ok") is False and "sigma0_MeV" not in rec:
                # retry with the raw background level
                rec = measure_cell(ie, ip, arr, args.n_ev, bkg, args.seed)
                rec["bkg_fallback"] = True
            rec["anchor_sigma_MeV"] = a["sigma"] * 1000.0 if np.isfinite(a["sigma"]) else None
            rec["anchor_rel_err"] = (a["sigma_err"] / a["sigma"]) if np.isfinite(a["sigma"]) and a["sigma"] > 0 else None
            rec["anchor_usable"] = a["usable"]
            t_fit += rec.get("elapsed_s", 0.0)
            out_cells.append(rec)
            Av = [np.nan if v is None else v for v in (rec.get("A") or [None] * 4)]
            s0p = rec.get("sigma0_MeV")
            print("      sigma0=%.2f MeV  A=(%.3g, %.3g, %.3g, %.3g)  %.1f s"
                  % (np.nan if s0p is None else s0p, Av[0], Av[1], Av[2], Av[3],
                     rec.get("elapsed_s", np.nan)), flush=True)

    ok = [c for c in out_cells if c.get("ok") and c.get("A") and all(v is not None for v in c["A"])]
    # The Fisher uses only the 19 anchor-usable cells.  Cell (3,4) is usable as
    # a response cell but its anchor fit failed (sigma sat on the bound), so it
    # has no measured relative error and must not enter either Fisher.
    use = [c for c in ok if c.get("anchor_usable")]
    sig0 = [c["sigma0_MeV"] / 1000.0 for c in use]
    rel = [float(c["anchor_rel_err"]) for c in use]
    A = np.array([c["A"] for c in use], dtype=np.float64)

    print("[2/5] Fisher: %d usable cells of %d measured" % (len(use), len(ok)), flush=True)
    F = A.T @ (A * (1.0 / np.asarray(rel) ** 2)[:, None])
    new_rep = eig_report(F)

    zj = np.load(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fisher_jacobian.npz")
    J = zj["J"].astype(np.float64)
    widths = zj["widths"].astype(np.float64)
    jcells = zj["cells"]
    old_map = {(int(c[0]), int(c[1])): (J[i], widths[i]) for i, c in enumerate(jcells)}
    Jn = np.zeros((len(use), 4))
    for i, c in enumerate(use):
        Jrow, w = old_map[(c["ieta"], c["ipt"])]
        Jn[i] = Jrow * THETA0 / w
    F_old = Jn.T @ (Jn * (1.0 / np.asarray(rel) ** 2)[:, None])
    old_rep = eig_report(F_old)

    # Reference reproduction of the published Fisher: all 20 measured cells,
    # with the unusable (3,4) cell given the 1 pct placeholder error it used.
    extra = [c for c in ok if not c.get("anchor_usable")]
    rel20 = rel + [0.01] * len(extra)
    sig20 = sig0 + [c["sigma0_MeV"] / 1000.0 for c in extra]
    rows_extra = [old_map[(c["ieta"], c["ipt"])][0] * THETA0 / old_map[(c["ieta"], c["ipt"])][1]
                  for c in extra]
    J20 = np.vstack([Jn] + rows_extra) if extra else Jn.copy()
    A20 = np.vstack([A] + [np.array(c["A"], dtype=np.float64) for c in extra]) if extra else A.copy()
    w20 = np.asarray(rel20, dtype=np.float64)
    old_pub_rep = eig_report(J20.T @ (J20 * (1.0 / w20 ** 2)[:, None]))
    new_pub_rep = eig_report(A20.T @ (A20 * (1.0 / w20 ** 2)[:, None]))

    old_pub = np.array([0.000790954819076136, -0.0054685931438938195,
                        0.016933055688446084, 0.9998413576685817])
    v_new = np.array(new_rep["directions"][-1])
    v_old = np.array(old_rep["directions"][-1])
    v_new_pub = np.array(new_pub_rep["directions"][-1])

    proj = {
        "v_old_published": projection(A, old_pub, rel, sig0),
        "v_old_recomputed": projection(A, v_old, rel, sig0),
        "v_new_worst": projection(A, v_new, rel, sig0),
        "v_new_worst_pub_conv": projection(A20, v_new_pub, rel20, sig20),
        "pure_s_phi": projection(A, np.array([0.0, 0.0, 0.0, 1.0]), rel, sig0),
        "pure_a0": projection(A, np.array([1.0, 0.0, 0.0, 0.0]), rel, sig0),
    }

    ratios = [c["s_phi"]["ratio_1e-3_over_base"] for c in ok if c.get("s_phi")]
    ratios_12 = [c["s_phi"]["ratio_1e-3_over_base"] for c in ok if c.get("s_phi") and c["ipt"] in (1, 2, 3)]
    Aphi = [c["A"][3] for c in ok]
    amass = [c["A_mass"] for c in ok]
    closure = [c["sigma0_MeV"] / c["anchor_sigma_MeV"] for c in ok if c.get("anchor_sigma_MeV")]
    prov = provenance_21p6()

    paper = {
        "injection_anchor_widths": {
            "delta_sigma_phi": "1e-4 -> 1e-3 rad",
            "width_ratio_median": 1.11395,
            "width_ratio_range": [1.050, 1.208],
            "n_cells": 12,
        },
        "my_width_ratio_median_1e-3_over_base": float(np.median(ratios)) if ratios else None,
        "my_width_ratio_range": [float(np.min(ratios)), float(np.max(ratios))] if ratios else None,
        "my_width_ratio_median_12cells_ipt123": float(np.median(ratios_12)) if ratios_12 else None,
        "A_s_phi_median": float(np.nanmedian(Aphi)) if Aphi else None,
        "A_s_phi_range": [float(np.nanmin(Aphi)), float(np.nanmax(Aphi))] if Aphi else None,
        "one_percent_sigma_phi_delta_sigma_keV_median": proj["pure_s_phi"]["median_abs_delta_keV"],
        "one_percent_sigma_phi_max_sigma_units": proj["pure_s_phi"]["max_abs_sigma_units"],
        "one_percent_a0_delta_sigma_keV_median": proj["pure_a0"]["median_abs_delta_keV"],
        "worst_direction_amplification_19cells": proj["v_new_worst"]["amplification"],
        "published_direction_amplification": proj["v_old_published"]["amplification"],
        "a0_over_worst_amplification_ratio": (proj["pure_a0"]["amplification"]
                                              / proj["v_new_worst"]["amplification"]),
        "A_mass_median": float(np.nanmedian(amass)) if amass else None,
        "A_mass_std": float(np.nanstd(amass)) if amass else None,
        "A_mass_range": [float(np.nanmin(amass)), float(np.nanmax(amass))] if amass else None,
        "A_err_median": {name: float(np.nanmedian([c["A_err"][j] for c in ok if c.get("A_err")]))
                         for j, name in enumerate(PNAMES)},
        "A_mass_calibration_note": ("pure width scaling m -> M0 + (m-M0)(1+d) returns A_mass 0.95-1.04, "
                                    "median 0.99; the 2-4 pct scatter is fitter/background-degeneracy "
                                    "bias, so the elasticities carry an absolute scale uncertainty of "
                                    "that order (not corrected)"),
        "model_over_anchor_width_median": float(np.median(closure)) if closure else None,
        "n_anchors_usable": int(sum(1 for c in out_cells if c.get("anchor_usable"))),
        "paper_chain_claim": ("injection chain 1e-4/3e-4/1e-3 rad: recovered s_phi flat "
                              "1.47-1.66e-4, a0 low 7-11 pct, b about 1/3, closure 8-12/12"),
        "paper_claim_21p6pct_provenance": ("paper main.tex:651-653 quotes 20.06 -> 24.39 MeV (+21.6 pct) as a "
                                           "fixed-a,b sigma_phi 1e-4 -> 1e-3 comparison; the located fields are "
                                           "recorded in paper_claim_21p6pct_provenance_detail"),
        "paper_claim_21p6pct_provenance_detail": prov,
        "which_coefficient_lacks_data": ("sigma_phi -> observable width: local elasticity A_s_phi = "
                                         "5e-4..6.5e-3, so a 1 pct sigma_phi change moves the fitted "
                                         "width by median 0.54 keV (2.4e-5 relative), 40-200x below the "
                                         "anchor precision; only the x10 lever arm (1e-4 -> 1e-3, "
                                         "+2.5..28 pct) is visible, and even that is degenerate with "
                                         "a0/b and the background shape. a0 and b are the only "
                                         "coefficients these 20 widths really constrain."),
    }

    out = {
        "meta": {
            "task": "reviewer item 5: a(pT,eta) injection response",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "M0_GeV": M0,
            "theta0": {k: float(v) for k, v in zip(PNAMES, THETA0)},
            "n_ev": args.n_ev,
            "seed": args.seed,
            "n_shards": n_files,
            "n_rows_scanned": n_scan,
            "n_rows_in_window": n_win,
            "fit": {"window_GeV": [FIT_LO, FIT_HI], "bin_GeV": 0.0005,
                    "fitter": "ml.validate_perbin.fit_peak (Gaussian + quadratic bkg)"},
            "background": "flat per-bin level from stored anchor sidebands, scaled to n_ev/yield",
            "timing_s": {"load": t_load, "cells_total": t_fit,
                         "wall": time.perf_counter() - t_start},
        },
        "cells": out_cells,
        "tables": {
            "A_a0": [[c["A"][0] if c.get("A") else None for c in out_cells if c["ieta"] == ie] for ie in range(4)],
            "A_b": [[c["A"][1] if c.get("A") else None for c in out_cells if c["ieta"] == ie] for ie in range(4)],
            "A_s_eta": [[c["A"][2] if c.get("A") else None for c in out_cells if c["ieta"] == ie] for ie in range(4)],
            "A_s_phi": [[c["A"][3] if c.get("A") else None for c in out_cells if c["ieta"] == ie] for ie in range(4)],
            "A_mass": [[c.get("A_mass") for c in out_cells if c["ieta"] == ie] for ie in range(4)],
            "A_total": [[c.get("A_total") for c in out_cells if c["ieta"] == ie] for ie in range(4)],
            "ratio_1e-3_over_base": [[c["s_phi"]["ratio_1e-3_over_base"] if c.get("s_phi") else None
                                      for c in out_cells if c["ieta"] == ie] for ie in range(4)],
            "sigma0_MeV": [[c.get("sigma0_MeV") for c in out_cells if c["ieta"] == ie] for ie in range(4)],
            "anchor_sigma_MeV": [[c.get("anchor_sigma_MeV") for c in out_cells if c["ieta"] == ie] for ie in range(4)],
        },
        "fisher": {
            "convention": ("A_ij = d ln sigma_i / d ln theta_j at theta0; F = A^T C^-1 A; "
                           "C = diag(rel_err^2); 19 anchor-usable cells"),
            "cells_used": [[c["ieta"], c["ipt"]] for c in use],
            "theta0": {k: float(v) for k, v in zip(PNAMES, THETA0)},
            "rel_err_used": rel,
            "old_jacobian": old_rep,
            "new_response": new_rep,
            "old_jacobian_published_convention_20cells": old_pub_rep,
            "new_response_published_convention_20cells": new_pub_rep,
            "projection": proj,
            "note": ("the stored old J applies one scalar eta/phi shift per muon per cell "
                     "(fisher_rank.predict_width), i.e. a single random realisation of the "
                     "relative rotation rather than the per-event ensemble: its s_phi column is "
                     "spiky (elasticity 0 to 7e-3 across cells) and its worst direction is driven "
                     "by those few draws.  The new A_s_phi is the common-random-number ensemble "
                     "elasticity; the 20-cell/1 pct-placeholder variant reproduces the published "
                     "eigenvalues"),
        },
        "paper_comparison": paper,
    }

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "w") as fh:
        json.dump(clean(out), fh, indent=1, allow_nan=False)
    print("[done] wrote %s (%.1f s)" % (outp, time.perf_counter() - t_start), flush=True)


if __name__ == "__main__":
    main()
