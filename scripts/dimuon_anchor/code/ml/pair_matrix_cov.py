"""Pair-matrix covariance propagation for the dimuon mass width.

Review comment #6: the pair matrix needs only each muon's kinematics, not an
independent truth.  This script builds, per event, the 1x6 Jacobian

    J = dm/d(pT1, eta1, phi1, pT2, eta2, phi2)

from the reconstructed ntuple, estimates a per-cell single-muon resolution
matrix C = diag(sigma_pT^2, sigma_eta^2, sigma_phi^2), and predicts

    sigma_m^2 = sum_ij J_i C_ij J_j

for the 20 J/psi anchor cells of results/anchoring/summary.json.  The prediction
is exact event-by-event: streaming the 18 shards once, we accumulate

    B0 = sum Jp^2 pT^2,  B1 = sum Jp^2 pT^2 eta^2,
    B2 = sum Jp^2 pT^2 eta^4,  B3 = sum Jp^2 pT^4,
    B4 = sum Je^2,  B5 = sum Jf^2,

so any (a0, s, b, sigma_eta, sigma_phi) can be evaluated without re-reading.

The mass formula is the exact dimuon mass with m_mu = 0.1056583755 GeV; the
massless approximation is wrong for this ntuple at the 10-100 MeV level.

Run:  python code/ml/pair_matrix_cov.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[2]
DATASET = Path(r"D:\otus_program_data\dimuon_anchor\datasets") / "dimuon_pairs_v1"
ANCHOR = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json"
CALIB = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "response" / "anchor_calibration.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "pair_matrix_cov.json"

M_LO, M_HI = 2.60, 3.55          # the fit window used by measure_anchor.py
M0 = 3.0969                       # J/psi pole, for display only
MU = 0.1056583755                 # muon mass, GeV
ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
PT_EDGES = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0])
TOL = 0.10                        # fixed-band pass criterion, as in the closure

# paper/main.tex:295-302
TOY = dict(a0=0.0090, s=0.0, b=3.3e-4, sigma_eta=3.0e-4, sigma_phi=1.0e-4)
# otus_core/detector.py DetectorConfig defaults
SIM = dict(a0=0.0125, s=0.18, b=1.6e-4, sigma_eta=2.0e-4, sigma_phi=3.0e-4)
# results/response/anchor_calibration.json override (fitted on real anchors, pT 5-15)
ANCHOR_OVERRIDE = dict(a0=0.010093598069637352, s=0.30842855114473294,
                       b=1.9807530556185393e-05, sigma_eta=2.0e-4, sigma_phi=3.0e-4)
PAPER_ANG = (3.0e-4, 1.0e-4)
COMMON_MODE = 6.0e-4
TAIL_F, TAIL_K = 0.045, 3.2


# --------------------------------------------------------------------------- #
# geometry / kinematics
# --------------------------------------------------------------------------- #
def wrap(dphi):
    return (dphi + np.pi) % (2.0 * np.pi) - np.pi


def mass_from_kin(pt1, eta1, phi1, pt2, eta2, phi2):
    s1, c1 = np.sinh(eta1), np.cosh(eta1)
    s2, c2 = np.sinh(eta2), np.cosh(eta2)
    e1 = np.sqrt(pt1 * pt1 * c1 * c1 + MU * MU)
    e2 = np.sqrt(pt2 * pt2 * c2 * c2 + MU * MU)
    pz1, pz2 = pt1 * s1, pt2 * s2
    dphi = wrap(phi1 - phi2)
    return np.sqrt(2.0 * MU * MU + 2.0 * (e1 * e2 - pt1 * pt2 * np.cos(dphi) - pz1 * pz2))


def jacobian(pt1, eta1, phi1, pt2, eta2, phi2, m):
    """Return J_p1, J_eta1, J_phi1, J_p2, J_eta2, J_phi2 = dm/dp."""
    s1, c1 = np.sinh(eta1), np.cosh(eta1)
    s2, c2 = np.sinh(eta2), np.cosh(eta2)
    e1 = np.sqrt(pt1 * pt1 * c1 * c1 + MU * MU)
    e2 = np.sqrt(pt2 * pt2 * c2 * c2 + MU * MU)
    pz1, pz2 = pt1 * s1, pt2 * s2
    dphi = wrap(phi1 - phi2)
    cd, sd = np.cos(dphi), np.sin(dphi)
    jp1 = 2.0 * ((pt1 * c1 * c1 / e1) * e2 - pt2 * cd - s1 * pz2) / (2.0 * m)
    jp2 = 2.0 * ((pt2 * c2 * c2 / e2) * e1 - pt1 * cd - s2 * pz1) / (2.0 * m)
    je1 = 2.0 * ((pt1 * pt1 * s1 * c1 / e1) * e2 - pt1 * c1 * pz2) / (2.0 * m)
    je2 = 2.0 * ((pt2 * pt2 * s2 * c2 / e2) * e1 - pt2 * c2 * pz1) / (2.0 * m)
    jf1 = 2.0 * pt1 * pt2 * sd / (2.0 * m)
    jf2 = -jf1
    return jp1, je1, jf1, jp2, je2, jf2


# --------------------------------------------------------------------------- #
# streaming accumulation
# --------------------------------------------------------------------------- #
KEYS = ("n", "m_sum", "pt_sum", "pt2_sum", "pt4_sum", "abseta_sum", "eta2_sum",
        "eta4_sum", "u0", "u1", "u2", "u3", "b0", "b1", "b2", "b3", "b4", "b5",
        "bcm", "s_pp", "s_ee", "s_ff", "s_pe", "s_pf", "s_ef",
        "s1_pp", "s1_ee", "s1_ff", "s1_pe", "s1_pf", "s1_ef",
        "s2_pp", "s2_ee", "s2_ff", "s2_pe", "s2_pf", "s2_ef")


def empty_acc():
    return {k: np.zeros(20, dtype=np.float64) for k in KEYS}


def add_arrays(acc, cell, arrays):
    for k, w in arrays.items():
        acc[k] += np.bincount(cell, weights=w, minlength=20)


def shard_arrays(m, pt1, eta1, phi1, pt2, eta2, phi2):
    jp1, je1, jf1, jp2, je2, jf2 = jacobian(pt1, eta1, phi1, pt2, eta2, phi2, m)
    p1sq, p2sq = pt1 * pt1, pt2 * pt2
    e1sq, e2sq = eta1 * eta1, eta2 * eta2
    return {
        "n": np.ones_like(m),
        "m_sum": m,
        "pt_sum": pt1 + pt2,
        "pt2_sum": p1sq + p2sq,
        "pt4_sum": p1sq * p1sq + p2sq * p2sq,
        "abseta_sum": np.abs(eta1) + np.abs(eta2),
        "eta2_sum": e1sq + e2sq,
        "eta4_sum": e1sq * e1sq + e2sq * e2sq,
        "u0": p1sq + p2sq,
        "u1": p1sq * e1sq + p2sq * e2sq,
        "u2": p1sq * e1sq * e1sq + p2sq * e2sq * e2sq,
        "u3": p1sq * p1sq + p2sq * p2sq,
        "b0": jp1 * jp1 * p1sq + jp2 * jp2 * p2sq,
        "b1": jp1 * jp1 * p1sq * e1sq + jp2 * jp2 * p2sq * e2sq,
        "b2": jp1 * jp1 * p1sq * e1sq * e1sq + jp2 * jp2 * p2sq * e2sq * e2sq,
        "b3": jp1 * jp1 * p1sq * p1sq + jp2 * jp2 * p2sq * p2sq,
        "b4": je1 * je1 + je2 * je2,
        "b5": jf1 * jf1 + jf2 * jf2,
        "bcm": (jp1 * pt1 + jp2 * pt2) ** 2,
        "s_pp": jp1 * jp1 + jp2 * jp2,
        "s_ee": je1 * je1 + je2 * je2,
        "s_ff": jf1 * jf1 + jf2 * jf2,
        "s_pe": jp1 * je1 + jp2 * je2,
        "s_pf": jp1 * jf1 + jp2 * jf2,
        "s_ef": je1 * jf1 + je2 * jf2,
        "s1_pp": jp1 * jp1, "s1_ee": je1 * je1, "s1_ff": jf1 * jf1,
        "s1_pe": jp1 * je1, "s1_pf": jp1 * jf1, "s1_ef": je1 * jf1,
        "s2_pp": jp2 * jp2, "s2_ee": je2 * je2, "s2_ff": jf2 * jf2,
        "s2_pe": jp2 * je2, "s2_pf": jp2 * jf2, "s2_ef": je2 * jf2,
    }


def load_anchor():
    d = json.loads(ANCHOR.read_text(encoding="utf-8"))
    slices = d["regions"]["jpsi"]["slices"]
    out = []
    for s in slices:
        f = s.get("fit") or {}
        out.append(dict(ieta=int(np.searchsorted(ETA_EDGES, s["abseta"][0] + 1e-9,
                                                    side="right") - 1),
                        ipt=int(np.searchsorted(PT_EDGES, 0.5 * (s["apt"][0] + s["apt"][1]),
                                                side="right") - 1),
                        n_window=float(s["n_window"]),
                        sigma=float(f.get("sigma", float("nan"))),
                        sigma_err=float(f.get("sigma_err", float("nan"))),
                        mu=float(f.get("mu", float("nan"))),
                        yield_events=float(f.get("yield_events", float("nan"))),
                        tail3=float(f.get("tail_frac_3sig", float("nan"))),
                        usable=bool(s.get("usable", False))))
    out.sort(key=lambda r: (r["ieta"], r["ipt"]))
    return d, out


def collect(shards):
    acc = empty_acc()
    acc_core = empty_acc()
    n_total = 0
    n_window = 0
    mass_check = None
    t0 = time.time()
    for k, sh in enumerate(shards, 1):
        with np.load(sh) as z:
            m = z["m"].astype(np.float64)
            pt1 = z["pt1"].astype(np.float64)
            eta1 = z["eta1"].astype(np.float64)
            phi1 = z["phi1"].astype(np.float64)
            pt2 = z["pt2"].astype(np.float64)
            eta2 = z["eta2"].astype(np.float64)
            phi2 = z["phi2"].astype(np.float64)
        n_total += m.size
        sel = (m >= M_LO) & (m < M_HI)
        m, pt1, eta1, phi1, pt2, eta2, phi2 = (a[sel] for a in (m, pt1, eta1, phi1, pt2, eta2, phi2))
        n_window += m.size
        if mass_check is None and m.size:
            calc = mass_from_kin(pt1[:2000], eta1[:2000], phi1[:2000],
                                 pt2[:2000], eta2[:2000], phi2[:2000])
            mass_check = float(np.max(np.abs(calc - m[:2000])) * 1000.0)
        abseta = 0.5 * (np.abs(eta1) + np.abs(eta2))
        apt = 0.5 * (pt1 + pt2)
        ie = np.clip(np.searchsorted(ETA_EDGES, abseta, side="right") - 1, 0, 3)
        ip = np.clip(np.searchsorted(PT_EDGES, apt, side="right") - 1, 0, 4)
        cell = (ie * 5 + ip).astype(np.int64)
        arrays = shard_arrays(m, pt1, eta1, phi1, pt2, eta2, phi2)
        add_arrays(acc, cell, arrays)
        # signal-enriched core, used only as a background diagnostic
        sig_cell = SIGMA_ANCHOR[cell]
        core = np.abs(m - M0) < 2.5 * sig_cell
        add_arrays(acc_core, cell[core], {kk: vv[core] for kk, vv in arrays.items()})
        if k % 3 == 0 or k == len(shards):
            print(f"  shard {k}/{len(shards)}  n_window={n_window:,}  "
                  f"wall={time.time() - t0:.0f}s", flush=True)
    return acc, acc_core, n_total, n_window, mass_check


# the anchor widths define the core; set after load_anchor()
SIGMA_ANCHOR = np.full(20, 0.058)


# --------------------------------------------------------------------------- #
# predictions
# --------------------------------------------------------------------------- #
def predict(params, acc):
    """Per-cell RMS: sigma_m^2 = (1/n) sum_events J C J^T."""
    a0, s, b, se, sp = params
    n = np.maximum(acc["n"], 1.0)
    var = (a0 * a0 * acc["b0"] + 2.0 * a0 * a0 * s * acc["b1"]
           + a0 * a0 * s * s * acc["b2"] + b * b * acc["b3"]
           + se * se * acc["b4"] + sp * sp * acc["b5"]) / n
    return np.where(acc["n"] > 0, np.sqrt(np.maximum(var, 0.0)), np.nan)


def components(params, acc, idx):
    """Per-cell mean variance contributions (GeV^2)."""
    a0, s, b, se, sp = params
    n = max(float(acc["n"][idx]), 1.0)
    return {
        "pt": float((a0 * a0 * acc["b0"][idx] + 2.0 * a0 * a0 * s * acc["b1"][idx]
                     + a0 * a0 * s * s * acc["b2"][idx] + b * b * acc["b3"][idx]) / n),
        "eta": float(se * se * acc["b4"][idx] / n),
        "phi": float(sp * sp * acc["b5"][idx] / n),
    }


def c_diag(params, acc, idx):
    a0, s, b, se, sp = params
    n = acc["n"][idx]
    if n <= 0:
        return dict(sigma_pt=float("nan"), sigma_eta=float("nan"), sigma_phi=float("nan"))
    # per-muon average of the pT variance (the two muons are pooled)
    var_pt = (a0 * a0 * acc["u0"][idx] + 2.0 * a0 * a0 * s * acc["u1"][idx]
              + a0 * a0 * s * s * acc["u2"][idx] + b * b * acc["u3"][idx]) / (2.0 * n)
    return dict(sigma_pt=float(np.sqrt(max(var_pt, 0.0))),
                sigma_eta=float(se), sigma_phi=float(sp),
                var_pt=float(max(var_pt, 0.0)), var_eta=float(se * se), var_phi=float(sp * sp))


def c_diag_at(params, pt, abseta):
    """C evaluated at the cell's mean kinematics (per-cell constant-C ansatz)."""
    a0, s, b, se, sp = params
    a = a0 * (1.0 + s * abseta * abseta)
    var_pt = (a * pt) ** 2 + (b * pt * pt) ** 2
    return dict(sigma_pt=float(np.sqrt(max(var_pt, 0.0))),
                sigma_eta=float(se), sigma_phi=float(sp),
                var_pt=float(max(var_pt, 0.0)),
                var_eta=float(se * se), var_phi=float(sp * sp))


def matrix6(diag):
    c = np.zeros((6, 6), dtype=np.float64)
    for off, v in ((0, diag["var_pt"]), (1, diag["var_eta"]), (2, diag["var_phi"])):
        c[off, off] = v
        c[off + 3, off + 3] = v
    return c


def s_matrix3(acc, idx, which=0):
    """Event-averaged sum of J_a J_b over both muons (which=0) or one muon."""
    p = "s_" if which == 0 else f"s{which}_"
    return np.array([[acc[p + "pp"][idx], acc[p + "pe"][idx], acc[p + "pf"][idx]],
                     [acc[p + "pe"][idx], acc[p + "ee"][idx], acc[p + "ef"][idx]],
                     [acc[p + "pf"][idx], acc[p + "ef"][idx], acc[p + "ff"][idx]]])


def s_matrix6(acc, idx):
    """Block-diagonal (S1, S2): Tr(C_pair S_pair) = Tr(C S1) + Tr(C S2)."""
    out = np.zeros((6, 6), dtype=np.float64)
    out[:3, :3] = s_matrix3(acc, idx, which=1)
    out[3:, 3:] = s_matrix3(acc, idx, which=2)
    return out


# --------------------------------------------------------------------------- #
# fitting
# --------------------------------------------------------------------------- #
def fit_model(acc, meas, err, mask, npar=5, guess=ANCHOR_OVERRIDE, verbose=True):
    se_fix, sp_fix = PAPER_ANG
    if npar == 3:
        x0s = [np.array([guess["a0"], guess["s"], guess["b"]]),
               np.array([TOY["a0"], 0.35, 3.3e-4]),
               np.array([SIM["a0"], 0.25, 1.6e-4])]
        lo = np.array([0.002, 0.0, 0.0])
        hi = np.array([0.03, 2.0, 1.5e-3])
    else:
        x0s = [np.array([guess["a0"], guess["s"], guess["b"], guess["sigma_eta"], guess["sigma_phi"]]),
               np.array([TOY["a0"], 0.35, 3.3e-4, 3.0e-4, 1.0e-4]),
               np.array([SIM["a0"], 0.18, 1.6e-4, 2.0e-4, 3.0e-4]),
               np.array([0.011, 0.5, 8e-5, 5e-4, 2e-4])]
        lo = np.array([0.002, 0.0, 0.0, 1e-5, 1e-6])
        hi = np.array([0.03, 2.0, 1.5e-3, 1.5e-3, 1.5e-3])

    def make(p):
        return (p[0], p[1], p[2], se_fix, sp_fix) if npar == 3 else tuple(p)

    def resid(p):
        return (predict(make(p), acc)[mask] - meas[mask]) / err[mask]

    best = None
    for x0 in x0s:
        try:
            r = optimize.least_squares(resid, x0, bounds=(lo, hi), method="trf",
                                       xtol=1e-13, ftol=1e-13, gtol=1e-13,
                                       max_nfev=50000)
        except Exception as exc:  # pragma: no cover
            if verbose:
                print(f"    fit start failed: {exc}")
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        raise RuntimeError("all fit starts failed")
    params = make(best.x)
    dof = max(int(mask.sum()) - npar, 1)
    chi2 = float(2.0 * best.cost)
    cov = np.linalg.pinv(best.jac.T @ best.jac)
    scale = max(chi2 / dof, 1.0)
    cov_s = cov * scale
    errs = np.sqrt(np.maximum(np.diag(cov_s), 0.0))
    corr = cov_s / np.outer(np.maximum(errs, 1e-30), np.maximum(errs, 1e-30))
    return dict(params=params, npar=npar, x=best.x, chi2=chi2, dof=dof,
                chi2_ndof=chi2 / dof, cov=cov_s, errs=errs, corr=corr,
                start=np.array(x0s[0]), cost=float(best.cost))


# --------------------------------------------------------------------------- #
# comparison / trends
# --------------------------------------------------------------------------- #
def metrics(pred, meas, err, dof_extra=0, mask=None):
    ok = np.isfinite(pred) & np.isfinite(meas) & (meas > 0)
    if mask is not None:
        ok = ok & mask
    p, y, e = pred[ok], meas[ok], err[ok]
    n = int(ok.sum())
    if n < 2:
        return dict(n=n)
    ratio = p / y
    out = dict(n=n)
    out["pearson"] = float(np.corrcoef(p, y)[0, 1])
    out["spearman"] = float(stats.spearmanr(p, y).statistic)
    slope, intercept = np.polyfit(p, y, 1)
    out["ols_slope"] = float(slope)
    out["ols_intercept"] = float(intercept)
    ss_res = float(np.sum((y - (slope * p + intercept)) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    out["r2"] = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    out["through_origin_slope"] = float(np.sum(p * y) / np.sum(p * p))
    out["loglog_slope"] = float(np.polyfit(np.log(p), np.log(y), 1)[0])
    out["median_ratio"] = float(np.median(ratio))
    out["mean_ratio"] = float(np.mean(ratio))
    out["rms_log_ratio"] = float(np.sqrt(np.mean(np.log(ratio) ** 2)))
    out["max_abs_ratio_minus_1"] = float(np.max(np.abs(ratio - 1.0)))
    out["chi2"] = float(np.sum(((p - y) / e) ** 2))
    out["chi2_ndof"] = out["chi2"] / max(n - dof_extra, 1)
    out["n_pass_10pct"] = int(np.sum(np.abs(ratio - 1.0) < TOL))
    out["pull_rms"] = float(np.sqrt(np.mean(((p - y) / e) ** 2)))
    return out


def trend(pred, meas, usable):
    out = {"per_eta_median_ratio": {}, "per_pt_median_ratio": {},
           "eta_ratio": {}, "pt_ratio": {}}
    for ie in range(4):
        m = usable & (np.arange(20) // 5 == ie)
        if m.any():
            out["per_eta_median_ratio"][str(ie)] = float(np.median(pred[m] / meas[m]))
    for ip in range(5):
        m = usable & (np.arange(20) % 5 == ip)
        if m.any():
            out["per_pt_median_ratio"][str(ip)] = float(np.median(pred[m] / meas[m]))
    for ip in range(5):
        a, b = 0 * 5 + ip, 3 * 5 + ip
        if usable[a] and usable[b]:
            out["eta_ratio"][str(ip)] = dict(meas=float(meas[b] / meas[a]),
                                             pred=float(pred[b] / pred[a]))
    for ie in range(4):
        for lo, hi in ((1, 3), (1, 4)):
            a, b = ie * 5 + lo, ie * 5 + hi
            if usable[a] and usable[b]:
                out["pt_ratio"][f"{ie}:{lo}->{hi}"] = dict(
                    meas=float(meas[b] / meas[a]), pred=float(pred[b] / pred[a]))
    return out


def signed_clean(obj):
    if isinstance(obj, dict):
        return {str(k): signed_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [signed_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=0, help="limit shards (debug)")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    global SIGMA_ANCHOR
    _, anchor = load_anchor()
    SIGMA_ANCHOR = np.array([a["sigma"] if a["usable"] else 0.058 for a in anchor])
    usable = np.array([a["usable"] for a in anchor], dtype=bool)
    meas = np.array([a["sigma"] for a in anchor], dtype=np.float64)
    err = np.array([a["sigma_err"] for a in anchor], dtype=np.float64)

    shards = sorted(DATASET.glob("part-*.npz"))
    if args.shards:
        shards = shards[:args.shards]
    print(f"{len(shards)} shards, {usable.sum()}/20 anchor cells usable")
    acc, acc_core, n_total, n_window, mass_check = collect(shards)
    print(f"total pairs {n_total:,}  window {n_window:,}  "
          f"anchor n_window {int(sum(a['n_window'] for a in anchor)):,}  "
          f"mass check {mass_check:.2e} MeV")

    # ---- models ----
    models = {}
    models["toy_paper"] = dict(params=(TOY["a0"], TOY["s"], TOY["b"], TOY["sigma_eta"], TOY["sigma_phi"]),
                               npar=0, source="paper/main.tex:295-302 (reference response)",
                               kind="prior")
    models["sim_default"] = dict(params=(SIM["a0"], SIM["s"], SIM["b"], SIM["sigma_eta"], SIM["sigma_phi"]),
                                 npar=0, source="otus_core/detector.py DetectorConfig defaults",
                                 kind="prior")
    models["anchor_override"] = dict(params=(ANCHOR_OVERRIDE["a0"], ANCHOR_OVERRIDE["s"],
                                             ANCHOR_OVERRIDE["b"], ANCHOR_OVERRIDE["sigma_eta"],
                                             ANCHOR_OVERRIDE["sigma_phi"]),
                                     npar=0,
                                     source="C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/response/anchor_calibration.json override, fitted on real J/psi anchors at pair pT 5-15 GeV",
                                     kind="data-calibrated")

    fits = {}
    fits["fit_all_5p"] = fit_model(acc, meas, err, usable, npar=5)
    fits["fit_all_3p"] = fit_model(acc, meas, err, usable, npar=3)
    mid = usable & np.isin(np.arange(20) % 5, [1, 2])
    fits["fit_midpt_5p"] = fit_model(acc, meas, err, mid, npar=5)
    central = usable & (np.arange(20) // 5 <= 1)
    fits["fit_central_5p"] = fit_model(acc, meas, err, central, npar=5)
    lowpt = usable & (np.arange(20) % 5 <= 2)
    fits["fit_lowpt_5p"] = fit_model(acc, meas, err, lowpt, npar=5)

    for name, f in fits.items():
        print(f"{name}: chi2/ndof={f['chi2_ndof']:.2f}  params="
              + ", ".join(f"{p:.6g}" for p in f["params"]))
        models[name] = dict(params=f["params"], npar=f["npar"], kind="fit",
                            chi2=f["chi2"], dof=f["dof"], chi2_ndof=f["chi2_ndof"],
                            errs=f["errs"].tolist(), corr=f["corr"].tolist(),
                            source="least-squares fit to the anchor widths")

    # ---- per-cell ----
    cells = []
    for i in range(20):
        a = anchor[i]
        d = c_diag(models["fit_all_5p"]["params"], acc, i)
        d3p = c_diag(models["fit_all_3p"]["params"], acc, i)
        s3 = s_matrix3(acc, i)
        s3_1 = s_matrix3(acc, i, which=1)
        s3_2 = s_matrix3(acc, i, which=2)
        s6 = s_matrix6(acc, i)
        c6 = matrix6(d)
        preds = {}
        for name, m in models.items():
            sig = float(predict(m["params"], acc)[i])
            comp = components(m["params"], acc, i)
            preds[name] = dict(sigma_m_GeV=sig,
                               ratio=float(sig / meas[i]) if meas[i] > 0 else None,
                               components_GeV2=comp,
                               components_MeV={k: float(1000.0 * math.sqrt(max(v, 0.0)))
                                               for k, v in comp.items()})
        # exact vs constant-C: mean-kinematics C (literal per-cell C) and
        # event-averaged C (diagnostic; outlier-dominated in the broadest bins)
        mk_pt = float(acc["pt_sum"][i] / (2.0 * acc["n"][i]))
        mk_abseta = float(acc["abseta_sum"][i] / (2.0 * acc["n"][i]))
        cm5 = c_diag_at(models["fit_all_5p"]["params"], mk_pt, mk_abseta)
        cm3 = c_diag_at(models["fit_all_3p"]["params"], mk_pt, mk_abseta)
        var_const = float(np.trace(c6 @ s6) / max(float(acc["n"][i]), 1.0))
        var_const_mean5 = float(np.trace(matrix6(cm5) @ s6) / max(float(acc["n"][i]), 1.0))
        var_const_mean3 = float(np.trace(matrix6(cm3) @ s6) / max(float(acc["n"][i]), 1.0))
        cells.append(dict(
            ieta=a["ieta"], ipt=a["ipt"],
            abseta=[float(ETA_EDGES[a["ieta"]]), float(ETA_EDGES[a["ieta"] + 1])],
            apt=[float(PT_EDGES[a["ipt"]]), float(PT_EDGES[a["ipt"] + 1])],
            n_window=int(acc["n"][i]),
            n_anchor_window=int(round(a["n_window"])),
            n_match=bool(int(acc["n"][i]) == int(round(a["n_window"]))),
            mean_kinematics=dict(
                pt=float(acc["pt_sum"][i] / (2.0 * acc["n"][i])),
                abseta=float(acc["abseta_sum"][i] / (2.0 * acc["n"][i])),
                eta_rms=float(np.sqrt(acc["eta2_sum"][i] / (2.0 * acc["n"][i]))),
                m=float(acc["m_sum"][i] / acc["n"][i])),
            sigma_meas_GeV=float(meas[i]), sigma_meas_err_GeV=float(err[i]),
            mu_GeV=float(a["mu"]), yield_events=float(a["yield_events"]),
            tail_frac_3sig=float(a["tail3"]), usable=bool(a["usable"]),
            s_matrix_sum_3x3=s3.tolist(),
            s_matrix_muon1_3x3=s3_1.tolist(),
            s_matrix_muon2_3x3=s3_2.tolist(),
            s_pair_6x6=s6.tolist(),
            j_rms={f"muon{k}": dict(
                pt=float(np.sqrt(acc[f"s{k}_pp"][i] / acc["n"][i])),
                eta=float(np.sqrt(acc[f"s{k}_ee"][i] / acc["n"][i])),
                phi=float(np.sqrt(acc[f"s{k}_ff"][i] / acc["n"][i])))
                for k in (1, 2)},
            c_fit_all_5p=dict(diag=d, pair_matrix_6x6=c6.tolist()),
            c_fit_all_3p=dict(diag=d3p, pair_matrix_6x6=matrix6(d3p).tolist()),
            c_cell_mean_5p=dict(diag=cm5, pair_matrix_6x6=matrix6(cm5).tolist()),
            c_cell_mean_3p=dict(diag=cm3, pair_matrix_6x6=matrix6(cm3).tolist()),
            sigma_m_constC_mean_5p_GeV=float(np.sqrt(max(var_const_mean5, 0.0))),
            sigma_m_constC_mean_3p_GeV=float(np.sqrt(max(var_const_mean3, 0.0))),
            sigma_m_constC_GeV=float(np.sqrt(max(var_const, 0.0))),
            sigma_m_constC_3p_GeV=float(np.sqrt(max(
                float(np.trace(matrix6(d3p) @ s6)) / max(float(acc["n"][i]), 1.0), 0.0))),
            sigma_m_exact_GeV=float(predict(models["fit_all_5p"]["params"], acc)[i]),
            predictions=preds,
        ))

    # ---- comparison / trend ----
    comparison = {}
    trends = {}
    for name, m in models.items():
        pred = predict(m["params"], acc)
        comparison[name] = metrics(pred, meas, err, dof_extra=m.get("npar", 0), mask=usable)
        comparison[name]["model_params"] = m["params"]
        comparison[name]["model_kind"] = m["kind"]
        trends[name] = trend(pred, meas, usable)

    # ---- out-of-sample ----
    oos = {}
    splits = {
        "fit_midpt_5p": (mid, "ipt 5-8 and 8-15 GeV", "ipt 3.5-5, 15-40 and 40-200 GeV"),
        "fit_central_5p": (central, "abseta 0-1.2", "abseta 1.2-2.4"),
        "fit_lowpt_5p": (lowpt, "apt 3.5-15 GeV", "apt 15-200 GeV"),
    }
    for name, (train, train_desc, test_desc) in splits.items():
        pred = predict(fits[name]["params"], acc)
        test = usable & ~train
        oos[name] = dict(train_mask=train.tolist(), test_mask=test.tolist(),
                         train_desc=train_desc, test_desc=test_desc,
                         params=fits[name]["params"],
                         param_errs=fits[name]["errs"].tolist(),
                         n_train=int(train.sum()), n_test=int(test.sum()),
                         train_metrics=metrics(pred, meas, err,
                                               dof_extra=fits[name]["npar"], mask=train),
                         test_metrics=metrics(pred, meas, err, mask=test),
                         cells=[int(x) for x in np.where(test)[0]])
    # anchor_override: calibration range ipt1-2 vs the rest
    pred_ao = predict(models["anchor_override"]["params"], acc)
    cal = usable & np.isin(np.arange(20) % 5, [1, 2])
    rest = usable & ~cal
    oos["anchor_override"] = dict(train_mask=cal.tolist(), test_mask=rest.tolist(),
                                  train_desc="ipt 5-8 and 8-15 GeV (calibration range)",
                                  test_desc="ipt 3.5-5, 15-40 and 40-200 GeV",
                                  params=models["anchor_override"]["params"], npar=0,
                                  n_train=int(cal.sum()), n_test=int(rest.sum()),
                                  train_metrics=metrics(pred_ao, meas, err, mask=cal),
                                  test_metrics=metrics(pred_ao, meas, err, mask=rest),
                                  cells=[int(x) for x in np.where(rest)[0]])

    # ---- background diagnostic (full window vs signal-enriched core) ----
    bg = {}
    for name, m in models.items():
        p_full = predict(m["params"], acc)
        p_core = predict(m["params"], acc_core)
        rel = np.where(p_full > 0, p_core / p_full - 1.0, np.nan)
        bg[name] = dict(median_ratio_core_over_full=float(np.median(p_core / p_full)),
                        max_abs_rel_shift=float(np.nanmax(np.abs(rel))),
                        per_cell_rel_shift=[float(x) if math.isfinite(x) else None for x in rel])

    # ---- closure relation ----
    closure = {}
    seed_map = {}
    try:
        seed = json.loads((ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_seed40_100.json").read_text())
        seed_map = {(b["ieta"], b["ipt"]): b["sigma_sim"] / b["sigma_meas"] for b in seed["per_bin"]}
        idx = [i for i, a in enumerate(anchor) if (a["ieta"], a["ipt"]) in seed_map and a["usable"]]
        r_c = np.array([seed_map[(anchor[i]["ieta"], anchor[i]["ipt"])] - 1.0 for i in idx])
        r_p = {}
        for name in ("toy_paper", "sim_default", "anchor_override", "fit_all_5p", "fit_midpt_5p"):
            pred = predict(models[name]["params"], acc)
            r_p[name] = pred[idx] / meas[idx] - 1.0
        closure = dict(source="C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_seed40_100.json (sigma_sim/sigma_meas)",
                       n=len(idx), cells=[(anchor[i]["ieta"], anchor[i]["ipt"]) for i in idx],
                       closure_ratio_minus_1=r_c.tolist())
        for name, r in r_p.items():
            closure[name] = dict(pearson=float(np.corrcoef(r, r_c)[0, 1]),
                                 spearman=float(stats.spearmanr(r, r_c).statistic),
                                 slope=float(np.polyfit(r, r_c, 1)[0]),
                                 rms=float(np.sqrt(np.mean(r ** 2))))
    except Exception as exc:  # pragma: no cover
        closure = dict(error=str(exc))
    try:
        cu = json.loads((ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_uncertainties.json").read_text())
        rows = {(r["ieta"], r["ipt"]): r for r in cu["rows"] if r["region"] == "jpsi"}
        idx2 = [i for i, a in enumerate(anchor) if (a["ieta"], a["ipt"]) in rows and a["usable"]]
        r2 = np.array([rows[(anchor[i]["ieta"], anchor[i]["ipt"])]["ratio"] - 1.0 for i in idx2])
        cells2 = [(anchor[i]["ieta"], anchor[i]["ipt"]) for i in idx2]
        common = [c for c in cells2 if c in seed_map]
        closure["closure_uncertainties_model"] = dict(
            note="a different model from seed40_100; ratio convention sigma_sim/sigma_meas",
            n=len(idx2), cells=cells2, ratio_minus_1=r2.tolist(),
            n_common=len(common),
            pearson_vs_seed=(float(np.corrcoef(
                [rows[c]["ratio"] - 1.0 for c in common],
                [seed_map[c] - 1.0 for c in common])[0, 1]) if len(common) > 2 else None))
    except Exception as exc:  # pragma: no cover
        closure["closure_uncertainties_error"] = str(exc)

    # ---- common mode / tail ----
    cm = {}
    try:
        cm_raw = json.loads((ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode_bound.json").read_text())
        cm["model_independent_bound"] = cm_raw["model_independent_bound"]["statement"]
    except Exception:
        cm["model_independent_bound"] = None
    a0, s, b, se, sp = models["fit_all_5p"]["params"]
    cm["sigma_cm"] = COMMON_MODE
    cm["sigma_cm_contribution_MeV"] = [
        float(1000.0 * COMMON_MODE * np.sqrt(max(acc["bcm"][i], 0.0) / max(acc["n"][i], 1.0)))
        for i in range(20)]
    cm["sigma_cm_fractional_increase"] = [
        float(COMMON_MODE * np.sqrt(max(acc["bcm"][i], 0.0) / max(acc["n"][i], 1.0))
              / predict(models["fit_all_5p"]["params"], acc)[i])
        for i in range(20)]
    tail = dict(f=TAIL_F, k=TAIL_K,
                rms_inflation_if_present=float(np.sqrt((1 - TAIL_F) + TAIL_F * TAIL_K ** 2)),
                note="the data tail_frac_3sig is ~0; the sim tail is not included in the core prediction")

    # ---- build JSON ----
    out = dict(
        schema_version=1,
        meta=dict(
            generated_by="C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/pair_matrix_cov.py",
            generated_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
            dataset=str(DATASET.relative_to(ROOT)),
            n_shards=len(shards),
            n_pairs=int(n_total),
            n_window=int(n_window),
            anchor_n_window=int(sum(a["n_window"] for a in anchor)),
            window_GeV=[M_LO, M_HI],
            m0_GeV=M0,
            mu_mass_GeV=MU,
            mass_formula_check_max_MeV=mass_check,
            cell_definition="abseta=0.5(|eta1|+|eta2|), apt=0.5(pt1+pt2), edges as in code/measure_anchor.py:220-225",
            jacobian="analytic, J_a=(1/2m) dm^2/dp_a, exact dimuon mass with m_mu",
            interpretation=(
                "pair matrix C_pair = blockdiag(C, C) is the 6x6 covariance of "
                "(pT1,eta1,phi1,pT2,eta2,phi2); S_pair is the event-averaged outer "
                "product sum over both muons; sigma_m^2 = Tr(C_pair S_pair). The "
                "diagonal-C model has no cross-muon or pt-eta-phi correlations. "
                "The prediction is the event average <J C J^T>, not J at mean kinematics."),
            note=("the anchor widths are Gaussian core widths; the ntuple window "
                  "contains a large combinatorial background, so the signal-enriched "
                  "core is used as a diagnostic, not as the primary prediction"),
        ),
        anchor=dict(source="C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json regions.jpsi",
                    n_usable=int(usable.sum()),
                    inclusive_sigma_GeV=float(json.loads(ANCHOR.read_text())["regions"]["jpsi"]["inclusive"]["fit"]["sigma"]),
                    tolerance_fixed_band=TOL),
        c_models={k: dict(params=list(v["params"]), npar=v["npar"], kind=v["kind"],
                          source=v["source"],
                          **({kk: v[kk] for kk in ("chi2", "dof", "chi2_ndof", "errs", "corr")
                              if kk in v}))
                  for k, v in models.items()},
        cells=cells,
        comparison=comparison,
        trend=trends,
        out_of_sample=oos,
        background=dict(note="core = |m-m0|<2.5 sigma_meas; a signal-enriched diagnostic",
                        per_model=bg),
        closure_relation=closure,
        common_mode=cm,
        tail=tail,
        boundaries=[
            "C is diagonal: pt-eta, pt-phi and eta-phi correlations are set to zero and not measured event-by-event in this ntuple.",
            "No cross-muon correlation except the optional common-mode term; the pair-level data alone bound the common-mode scale to <0.64% (results/ml/common_mode_bound.json), which does not exclude smaller correlations.",
            "Background is not subtracted: the prediction averages J over all events in the fit window, while sigma_meas is the signal core width; the core-vs-full shift quantifies this, not removes it.",
            "The absolute resolution scale is not measured truth-independently: the fitted C is calibrated on the same anchor widths (in-sample); only the out-of-sample splits test extrapolation, not an absolute truth.",
            "The anchor sigma is a Gaussian core width; non-Gaussian tails are not modeled. The data tail_frac_3sig is ~0, so this is small, but the sim tail (4.5% at 3.2 sigma) is not included in the core prediction.",
            "A pT scale bias shifts the peak, not the width, and is not constrained here.",
            "The 20 cells give 19 usable constraints for 3-5 parameters; the parameter correlation matrix shows which combinations are degenerate (notably the eta slope vs sigma_eta).",
            "The closure comparison uses the 12 seed40_100 cells; the closure_uncertainties rows are a different model and are reported only as a secondary pattern.",
        ],
    )
    out = signed_clean(out)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {path}  ({path.stat().st_size/1024:.0f} KiB)")
    # verification
    back = json.loads(path.read_text(encoding="utf-8"))
    assert len(back["cells"]) == 20
    print("json reload OK, cells", len(back["cells"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
