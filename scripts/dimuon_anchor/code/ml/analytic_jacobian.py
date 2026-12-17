"""Analytic Jacobian of the per-cell J/psi core width and the cell-selection re-analysis.

Review item 3 asked for three things:
  1. the analytic Jacobian J(20,4) evaluated on the *real* anchor cells, compared
     element by element with the numerical one in results/ml/fisher_jacobian.npz;
  2. the marginal uncertainties recomputed with the per-cell measured errors
     (plus the two flat variants the referee quotes, 0.43% and 0.353%);
  3. the cell selection redone exhaustively: every C(20,k) subset for k=4 and 5,
     ranked by the worst direction, and grouped by how many 40-200 GeV cells the
     subset contains (the referee's (b) paragraph).

Model
  A dimuon pair of mass m built from two muons obeys, to first order in the
  response,  var(ln m) = G . (a0^2, b^2, s_eta^2, s_phi^2)  with the per-pair
  coefficients (identical to tmp/r3pkg/.../toy_fitted_point.py, G(si))
      ga = 0.25 * [ (1+si eta1^2)^2 + (1+si eta2^2)^2 ]
      gb = 0.25 * (pt1^2 + pt2^2)
      ge = 2 * ( sinh(deta) / D )^2
      gf = 2 * ( sin(dphi)  / D )^2 ,   D = 2 ( cosh(deta) - cos(dphi) )
  so that the core width is w = M0 sqrt(<G>.theta^2) and
      J_i = d w / d theta_i = M0 G_i theta_i / sqrt(<G>.theta^2)  >= 0 always.
  gf >= 0 identically: the analytic d w / d s_phi can never be negative.

Outputs  results/ml/analytic_jacobian.json
Run      python code/ml/analytic_jacobian.py
"""
from __future__ import annotations

import itertools
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from measure_anchor import ETA_EDGES, PT_EDGES  # noqa: E402
from ml.fisher_rank import N_PER_CELL, THETA0, cell_truth, predict_width  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402
from otus_core import RESONANCES, kin_from_muons, rebuild_at_mass_4vec  # noqa: E402

M0 = float(RESONANCES["jpsi"].mass)
MU = 0.1056583755
WIN = 0.15          # the mass window used by fisher_rank (M0 +- 150 MeV)
WIN_CORE = 0.05     # cross-check window
NCELL = 20
NAMES = ("a0", "b", "s_eta", "s_phi")
# the family the referee refits (toy_fitted_point.py's second report(...) call)
TH_FIT = np.array([0.00913, 3.40e-4, 3.25e-4, 1.0e-4])
S_FIT = 0.406
SHARDS = sorted((Path(r"D:\otus_program_data\dimuon_anchor\datasets") / "dimuon_pairs_v1").glob("part-*.npz"))
MAX_SHARD = int(os.environ.get("AJ_SHARDS", "0")) or len(SHARDS)
SHARDS = SHARDS[:MAX_SHARD]
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "analytic_jacobian.json"
npz_path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fisher_jacobian.npz"


# --------------------------------------------------------------------------- #
# json helpers
# --------------------------------------------------------------------------- #
def num(x):
    """float or None; never NaN/Inf (json.dump(allow_nan=False) must not fail)."""
    x = float(x)
    return x if math.isfinite(x) else None


def dump(obj):
    return {k: (num(v) if isinstance(v, (float, np.floating)) else v) for k, v in obj.items()}


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return num(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    return o


# --------------------------------------------------------------------------- #
# cells
# --------------------------------------------------------------------------- #
def load_cells():
    summ = json.loads((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json").read_text(encoding="utf-8"))
    slices = summ["regions"]["jpsi"]["slices"]
    e_lo = list(ETA_EDGES[:-1])
    p_lo = list(PT_EDGES[:-1])
    cells = []
    for s in slices:
        ie = e_lo.index(round(s["abseta"][0], 6))
        ip = p_lo.index(round(s["apt"][0], 6))
        f = s["fit"]
        cells.append(dict(ie=ie, ip=ip, abseta=s["abseta"], apt=s["apt"],
                          sigma=f["sigma"], sigma_err=f["sigma_err"],
                          mu=f["mu"], yield_events=f["yield_events"],
                          n_window=s["n_window"], usable=bool(s["usable"]),
                          tail=s.get("tail_frac_3sig"),
                          bkg_frac=(s["sideband"]["bkg_per_bin"] *
                                    (1900.0) / s["n_window"])
                          if s.get("sideband") else None))
    cells.sort(key=lambda c: 5 * c["ie"] + c["ip"])
    assert [5 * c["ie"] + c["ip"] for c in cells] == list(range(NCELL))
    return cells


def err_measured(cells):
    return np.array([c["sigma_err"] / c["sigma"] if c["usable"] else 1e9 for c in cells])


# --------------------------------------------------------------------------- #
# per-pair G coefficients
# --------------------------------------------------------------------------- #
def pair_G(e1, e2, f1, f2, t1, t2):
    de = e1 - e2
    df = f1 - f2
    D = 2.0 * (np.cosh(de) - np.cos(df))
    ge = 2.0 * (np.sinh(de) / D) ** 2
    gf = 2.0 * (np.sin(df) / D) ** 2
    return ge, gf


def G_from_moments(S, theta, si):
    """G(20,4) from raw moment sums S[:, :13]; theta unused except for shape."""
    n = S[:, 0]
    me2 = S[:, 1] / n
    me4 = S[:, 2] / n
    ga = 0.25 * (2.0 + 2.0 * si * me2 + si * si * me4)
    gb = 0.25 * S[:, 3] / n
    ge = S[:, 4] / n
    gf = S[:, 5] / n
    return np.stack([ga, gb, ge, gf], axis=1)


def jac_from_G(G, theta):
    v = theta ** 2
    w2 = G @ v
    w = M0 * np.sqrt(w2)
    J = M0 * (G * theta) / np.sqrt(w2)[:, None]
    Jn = J * theta / w[:, None]
    return w, J, Jn


# --------------------------------------------------------------------------- #
# 1) truth sample identical to fisher_rank.cell_truth (verified), and its G
# --------------------------------------------------------------------------- #
def build_pool():
    return load_window(M0 - WIN, M0 + WIN, cap=600_000)


def truth_from_pool(pool, ie, ip, n_per=N_PER_CELL):
    ab = 0.5 * (np.abs(pool["eta1"]) + np.abs(pool["eta2"]))
    ap = 0.5 * (pool["pt1"] + pool["pt2"])
    sel = ((ab >= ETA_EDGES[ie]) & (ab < ETA_EDGES[ie + 1])
           & (ap >= PT_EDGES[ip]) & (ap < PT_EDGES[ip + 1]))
    idx_all = np.where(sel)[0]
    if idx_all.size < 500:
        return None, 0
    take = np.random.default_rng(0).choice(idx_all.size,
                                           size=min(n_per, idx_all.size),
                                           replace=False)
    idx = idx_all[take]
    mu1, mu2 = rebuild_at_mass_4vec(
        pool["pt1"][idx], pool["eta1"][idx], pool["phi1"][idx],
        pool["pt2"][idx], pool["eta2"][idx], pool["phi2"][idx], M0)
    k1, k2 = kin_from_muons(mu1), kin_from_muons(mu2)

    def flat(x):
        return np.asarray(x, dtype=np.float64).reshape(-1)

    return {"tpt": flat(k1["pt"]), "teta": flat(k1["eta"]), "tphi": flat(k1["phi"]),
            "upt": flat(k2["pt"]), "ueta": flat(k2["eta"]), "uphi": flat(k2["phi"])}, idx_all.size


def moments_of_truth(t):
    ge, gf = pair_G(t["teta"], t["ueta"], t["tphi"], t["uphi"], t["tpt"], t["upt"])
    n = ge.size
    return np.array([n, (t["teta"] ** 2 + t["ueta"] ** 2).sum(),
                     (t["teta"] ** 4 + t["ueta"] ** 4).sum(),
                     (t["tpt"] ** 2 + t["upt"] ** 2).sum(),
                     ge.sum(), gf.sum(), (ge ** 2).sum(), (gf ** 2).sum(),
                     ((t["tpt"] ** 2 + t["upt"] ** 2) ** 2).sum(),
                     0.0, 0.0, 0.0, 0.0])


# --------------------------------------------------------------------------- #
# 2) full-data moments with per-shard jackknife
# --------------------------------------------------------------------------- #
def scan_data():
    acc = np.zeros((len(SHARDS), NCELL, 13))
    n_pairs = 0
    t0 = time.time()
    for i, sh in enumerate(SHARDS):
        with np.load(sh) as z:
            m = z["m"]
            keep = np.abs(m - M0) < WIN
            if not keep.any():
                continue
            n_pairs += int(keep.sum())
            m = m[keep]
            pt1 = z["pt1"][keep].astype(np.float64)
            pt2 = z["pt2"][keep].astype(np.float64)
            e1 = z["eta1"][keep].astype(np.float64)
            e2 = z["eta2"][keep].astype(np.float64)
            f1 = z["phi1"][keep].astype(np.float64)
            f2 = z["phi2"][keep].astype(np.float64)
        ab = 0.5 * (np.abs(e1) + np.abs(e2))
        ap = 0.5 * (pt1 + pt2)
        ie = np.clip(np.searchsorted(ETA_EDGES, ab, side="right") - 1, 0, 3)
        ip = np.clip(np.searchsorted(PT_EDGES, ap, side="right") - 1, 0, 4)
        q = ie * 5 + ip
        ge, gf = pair_G(e1, e2, f1, f2, pt1, pt2)
        pt2r = (pt1 ** 2 + pt2 ** 2) * (M0 / m) ** 2
        core = np.abs(m - M0) < WIN_CORE
        cols = [
            (np.ones_like(q, dtype=np.float64), 0),
            (e1 ** 2 + e2 ** 2, 1),
            (e1 ** 4 + e2 ** 4, 2),
            (pt2r, 3),
            (ge, 4),
            (gf, 5),
            (ge ** 2, 6),
            (gf ** 2, 7),
            (pt2r ** 2, 8),
        ]
        for wt, j in cols:
            acc[i, :, j] = np.bincount(q, weights=wt, minlength=NCELL)
        for wt, j in ((np.ones_like(q, dtype=np.float64), 9), (pt2r, 10), (ge, 11), (gf, 12)):
            acc[i, :, j] = np.bincount(q[core], weights=wt[core], minlength=NCELL)
        print(f"  shard {i + 1}/{len(SHARDS)}  window pairs {int(keep.sum()):>7d}  "
              f"({time.time() - t0:.0f}s)")
    return acc, n_pairs


def jackknife_J(acc, theta, si):
    """Delete-one-shard jackknife of G and J."""
    n = acc.shape[0]
    tot = acc.sum(axis=0)
    G = G_from_moments(tot, theta, si)
    w, J, Jn = jac_from_G(G, theta)
    Jk = np.zeros((n, NCELL, 4))
    for i in range(n):
        S = tot - acc[i]
        Gi = G_from_moments(S, theta, si)
        _, Ji, _ = jac_from_G(Gi, theta)
        Jk[i] = Ji
    mean = Jk.mean(axis=0)
    se = np.sqrt((n - 1) / n * ((Jk - mean) ** 2).sum(axis=0))
    return G, w, J, Jn, se, mean


# --------------------------------------------------------------------------- #
# 3) Fisher / marginal
# --------------------------------------------------------------------------- #
def fisher_stats(Jn, err):
    A = Jn / err[:, None]
    F = A.T @ A
    ev = np.linalg.eigvalsh(F)
    pinv = np.linalg.pinv(F)
    return dict(conditional_pct=[100 / math.sqrt(max(d, 1e-300)) for d in np.diag(F)],
                marginal_pct=[100 * math.sqrt(max(x, 0.0)) for x in np.diag(pinv)],
                eig=[float(x) for x in ev],
                cond_Jn=float(np.linalg.cond(Jn)),
                # condition number of Jn C^-1/2 = sqrt(lambda_max/lambda_min(F));
                # kept under the historical name cond_F as an alias for old readers
                cond_JnCinvhalf=float(np.sqrt(ev[-1] / max(ev[0], 1e-300))),
                cond_F=float(np.sqrt(ev[-1] / max(ev[0], 1e-300))),
                cond_definition="cond(Jn C^-1/2) = sqrt(lambda_max/lambda_min of F); "
                                "cond_Jn is cond(Jn) with no error weighting",
                worst_rel_pct=100 / math.sqrt(max(ev[0], 1e-300)))


def subsets_stats(A, err, cells, k):
    """Exhaustive C(20,k). A = Jn (log-log rows). Returns arrays over subsets."""
    n = A.shape[0]
    n4 = np.array([c["ip"] for c in cells])
    idx = list(itertools.combinations(range(n), k))
    vals_rel = np.empty(len(idx))
    vals_phi = np.empty(len(idx))
    vals_worst_marg = np.empty(len(idx))
    cn = np.empty(len(idx))
    for j, S in enumerate(idx):
        F = (A[list(S)] / err[list(S), None]).T @ (A[list(S)] / err[list(S), None])
        ev = np.linalg.eigvalsh(F)
        vals_rel[j] = 1 / math.sqrt(max(ev[0], 1e-30))
        P = np.linalg.pinv(F)
        vals_phi[j] = 100 * math.sqrt(max(P[3, 3], 0.0))
        vals_worst_marg[j] = 100 * math.sqrt(max(np.max(np.diag(P)), 0.0))
        cn[j] = math.sqrt(ev[-1] / max(ev[0], 1e-300))
    n4c = np.array([sum(n4[i] == 4 for i in S) for S in idx])
    return dict(idx=idx, rel=vals_rel, phi=vals_phi, worst_marg=vals_worst_marg,
                cond=cn, n4=n4c)


def subsets_abs(J, w, cells, k, rel=0.01):
    """The referee's (b) metric: absolute units, flat 1% per cell."""
    A = J / (rel * w)[:, None]
    idx = list(itertools.combinations(range(J.shape[0]), k))
    vals = np.empty(len(idx))
    for j, S in enumerate(idx):
        F = A[list(S)].T @ A[list(S)]
        ev = np.linalg.eigvalsh(F)
        vals[j] = 1 / math.sqrt(max(ev[0], 1e-30))
    n4 = np.array([c["ip"] for c in cells])
    n4c = np.array([sum(n4[i] == 4 for i in S) for S in idx])
    return dict(idx=idx, vals=vals, n4=n4c)


def summarise_subsets(res, cells, k, label):
    idx, vals, n4c = res["idx"], res["rel"] if "rel" in res else res["vals"], res["n4"]
    order = np.argsort(vals)
    groups = {}
    for g in range(0, 5):
        m = n4c == g
        if m.any():
            groups[int(g)] = dict(n=int(m.sum()), median=float(np.median(vals[m])),
                                  best=float(vals[m].min()))
    top = []
    for j in order[:5]:
        S = idx[j]
        top.append(dict(value=float(vals[j]),
                        cells=[[int(cells[i]["ie"]), int(cells[i]["ip"])] for i in S],
                        n_40_200=int(n4c[j])))
    return dict(label=label, k=k, best=float(vals[order[0]]),
                median=float(np.median(vals)),
                worst=float(vals[order[-1]]),
                best_cells=[[int(cells[i]["ie"]), int(cells[i]["ip"])] for i in idx[order[0]]],
                best_n40=int(n4c[order[0]]), groups=groups, top5=top,
                n_subsets=int(len(idx)))


# --------------------------------------------------------------------------- #
def main() -> int:
    t0 = time.time()
    cells = load_cells()
    err = err_measured(cells)
    print("cells:", [(c["ie"], c["ip"]) for c in cells])

    # ---- truth sample (identical to fisher_rank) -------------------------- #
    pool = build_pool()
    print(f"truth pool (M0 +- {WIN}, cap 600k): {pool['m'].size} pairs")
    truths, n_pool = [], []
    for c in cells:
        t, npl = truth_from_pool(pool, c["ie"], c["ip"])
        truths.append(t)
        n_pool.append(npl)
    # self-check against the project's own cell_truth on two cells
    chk = []
    for c in (cells[0], cells[8]):
        t_ref = cell_truth(M0 - WIN, M0 + WIN, (ETA_EDGES[c["ie"]], ETA_EDGES[c["ie"] + 1],
                                                PT_EDGES[c["ip"]], PT_EDGES[c["ip"] + 1]))
        t_my, _ = truth_from_pool(pool, c["ie"], c["ip"])
        chk.append(float(max(np.max(np.abs(t_ref[k] - t_my[k])) for k in t_ref)))
    print("truth replication max|diff| vs cell_truth:", chk)

    St = np.stack([moments_of_truth(t) for t in truths])
    G_t = G_from_moments(St, THETA0, 0.0)
    w_t, J_t, Jn_t = jac_from_G(G_t, THETA0)
    print("analytic widths (truth sample) MeV:", np.round(1e3 * w_t, 1))

    # ---- numerical Jacobian, seed stability ------------------------------- #
    d = np.load(npz_path, allow_pickle=False)
    J_npz, w_npz, cells_npz = d["J"], d["widths"], d["cells"].astype(int)
    assert [tuple(x) for x in cells_npz] == [(c["ie"], c["ip"]) for c in cells]
    SEEDS = (5, 6, 7, 8, 9)
    J_seed = np.zeros((len(SEEDS), NCELL, 4))
    for si, seed in enumerate(SEEDS):
        for ci, t in enumerate(truths):
            if t is None or t["tpt"].size < 500:
                J_seed[si, ci] = np.nan
                continue
            for i in range(4):
                h = max(abs(THETA0[i]) * 0.05, 1e-6)
                tp = THETA0.copy(); tp[i] += h
                tm = THETA0.copy(); tm[i] -= h
                J_seed[si, ci, i] = (predict_width(t, tp, seed=seed)
                                     - predict_width(t, tm, seed=seed)) / (2 * h)
        print(f"  numerical J at seed {seed} done ({time.time() - t0:.0f}s)")
    J5 = J_seed[0]
    repro = float(np.max(np.abs(J5 - J_npz)))
    Jmed = np.nanmedian(J_seed, axis=0)
    Jstd = np.nanstd(J_seed, axis=0, ddof=1)
    print("max |J(seed 5) - J(npz)| =", repro)

    # ---- finite-difference noise floor, measured directly ------------------- #
    # A single seed gives one realisation of the central difference.  For the
    # eta/phi columns the step is so small that one realisation is dominated by
    # Monte Carlo scatter, so repeat the difference (same 8 seeds, common random
    # numbers within a seed) and quote the per-cell scatter.
    FD_SEEDS = tuple(range(5, 13))
    fd_eta = np.full((NCELL, len(FD_SEEDS)), np.nan)
    fd_phi = np.full((NCELL, len(FD_SEEDS)), np.nan)
    for ci, t in enumerate(truths):
        if t is None or t["tpt"].size < 500:
            continue
        for si, seed in enumerate(FD_SEEDS):
            for j, arr in ((2, fd_eta), (3, fd_phi)):
                h = max(abs(THETA0[j]) * 0.05, 1e-6)
                tp = THETA0.copy(); tp[j] += h
                tm = THETA0.copy(); tm[j] -= h
                arr[ci, si] = (predict_width(t, tp, seed=seed)
                               - predict_width(t, tm, seed=seed)) / (2 * h)
        print(f"  fd noise cell {ci} done ({time.time() - t0:.0f}s)")
    fd_noise = dict(
        seeds=list(FD_SEEDS),
        note=("single_seed_rel_noise = median_c std_seed(fd) / |analytic|; "
              "mean_over_analytic = median_c mean_seed(fd) / analytic"),
        single_seed_rel_noise=dict(
            s_eta=num(np.nanmedian(np.nanstd(fd_eta, axis=1, ddof=1) / np.abs(J_t[:, 2]))),
            s_phi=num(np.nanmedian(np.nanstd(fd_phi, axis=1, ddof=1) / np.abs(J_t[:, 3])))),
        mean_over_analytic=dict(
            s_eta=num(np.nanmedian(np.nanmean(fd_eta, axis=1) / J_t[:, 2])),
            s_phi=num(np.nanmedian(np.nanmean(fd_phi, axis=1) / J_t[:, 3]))),
        npz_over_analytic=dict(
            s_eta=num(np.nanmedian(J_npz[:, 2] / J_t[:, 2])),
            s_phi=num(np.nanmedian(J_npz[:, 3] / J_t[:, 3]))),
        per_cell=[dict(ieta=cells[i]["ie"], ipt=cells[i]["ip"],
                       analytic=[num(J_t[i, 2]), num(J_t[i, 3])],
                       npz=[num(J_npz[i, 2]), num(J_npz[i, 3])],
                       fd_mean=[num(np.nanmean(fd_eta[i])), num(np.nanmean(fd_phi[i]))],
                       fd_std=[num(np.nanstd(fd_eta[i], ddof=1)),
                               num(np.nanstd(fd_phi[i], ddof=1))],
                       fd_vals=[fd_eta[i], fd_phi[i]])
                  for i in range(NCELL)],
    )


    # ---- width-estimator bias at the widest cells ------------------------- #
    def raw_width(t, theta, seed=5):
        """Unweighted sigma of ln m for the same smeared sample (no h weighting)."""
        a0, b, se, sp = theta
        rng = np.random.default_rng(seed)
        out = []
        for tag in ("t", "u"):
            pt, eta, phi = t[f"{tag}pt"], t[f"{tag}eta"], t[f"{tag}phi"]
            sig = np.sqrt(a0 ** 2 + (b * pt) ** 2)
            out.append({"pt": pt * (1 + rng.normal(0, sig)),
                        "eta": eta + rng.normal(0, se), "phi": phi + rng.normal(0, sp)})
        m1, m2 = out
        px1 = m1["pt"] * np.cos(m1["phi"]); py1 = m1["pt"] * np.sin(m1["phi"])
        pz1 = m1["pt"] * np.sinh(m1["eta"])
        px2 = m2["pt"] * np.cos(m2["phi"]); py2 = m2["pt"] * np.sin(m2["phi"])
        pz2 = m2["pt"] * np.sinh(m2["eta"])
        e1 = np.sqrt(px1 ** 2 + py1 ** 2 + pz1 ** 2 + MU ** 2)
        e2 = np.sqrt(px2 ** 2 + py2 ** 2 + pz2 ** 2 + MU ** 2)
        m2s = (e1 + e2) ** 2 - (px1 + px2) ** 2 - (py1 + py2) ** 2 - (pz1 + pz2) ** 2
        m = np.sqrt(np.clip(m2s, 1e-8, None))
        return float(M0 * np.std(np.log(m / M0)))

    w_raw = np.array([raw_width(t, THETA0) if t is not None and t["tpt"].size >= 500 else np.nan
                      for t in truths])

    # ---- full data moments ------------------------------------------------ #
    print("scanning data shards ...")
    acc, n_pairs = scan_data()
    tot = acc.sum(axis=0)
    G_d = G_from_moments(tot, THETA0, 0.0)
    G_jk, w_d, J_d, Jn_d, Jse_d, Jmean_d = jackknife_J(acc, THETA0, 0.0)
    G_df = G_from_moments(tot, TH_FIT, S_FIT)
    w_df, J_df, Jn_df = jac_from_G(G_df, TH_FIT)
    # core-window variant
    S_core = tot.copy()
    S_core[:, 0] = tot[:, 9]
    S_core[:, 3] = tot[:, 10]
    S_core[:, 4] = tot[:, 11]
    S_core[:, 5] = tot[:, 12]
    # a0/s_eta weight in the core window is re-evaluated from the full window
    # moments of e^2, e^4 (unchanged); only gb/ge/gf change, which is the point.
    G_core = G_from_moments(S_core, THETA0, 0.0)
    G_core[:, 0] = G_d[:, 0]
    w_core, J_core, Jn_core = jac_from_G(G_core, THETA0)
    print("analytic widths (full data) MeV:", np.round(1e3 * w_d, 1))

    # ---- comparison table ------------------------------------------------- #
    ratio = np.where(np.abs(J_npz) > 1e-12, J_t / np.where(np.abs(J_npz) > 1e-12, J_npz, 1), np.nan)
    cmp_rows = []
    for i, c in enumerate(cells):
        cmp_rows.append(dict(
            ieta=c["ie"], ipt=c["ip"],
            n_data=int(tot[i, 0]), n_truth=int(n_pool[i]),
            sigma_meas_MeV=num(1e3 * c["sigma"]), err_meas_pct=num(100 * err[i]),
            usable=c["usable"],
            w_analytic_MeV=num(1e3 * w_d[i]), w_analytic_truthsample_MeV=num(1e3 * w_t[i]),
            w_npz_MeV=num(1e3 * w_npz[i]),
            G_a0_fitted=num(G_df[i, 0]), w_fitted_MeV=num(1e3 * w_df[i]),
            J_fitted=[num(x) for x in J_df[i]],
            w_raw_unweighted_MeV=num(1e3 * w_raw[i]),
            G_a0=num(G_d[i, 0]), G_b=num(G_d[i, 1]), G_eta=num(G_d[i, 2]), G_phi=num(G_d[i, 3]),
            J_analytic=[num(x) for x in J_d[i]],
            J_analytic_truth=[num(x) for x in J_t[i]],
            J_npz=[num(x) for x in J_npz[i]],
            J_seed_median=[num(x) for x in Jmed[i]],
            J_seed_std=[num(x) for x in Jstd[i]],
            ratio_J=[num(x) for x in ratio[i]],
            jackknife_rel_err_J=[num(x / max(abs(j), 1e-30)) for x, j in zip(Jse_d[i], J_d[i])],
        ))
    # elementwise comparison statistics (a0 and b columns are expected to agree;
    # the eta/phi columns are where the numerical finite difference is noise-limited)
    comp_stats = {}
    for j, nm in enumerate(NAMES):
        a, b_, s_ = J_t[:, j], J_npz[:, j], Jstd[:, j]
        comp_stats[nm] = dict(
            n_nonzero_num=int(np.sum(np.abs(b_) > 1e-9)),
            n_negative_num=int(np.sum(b_ < 0)),
            n_negative_analytic=int(np.sum(a < 0)),
            median_ratio_analytic_over_num=num(np.median(a / np.where(np.abs(b_) > 1e-12, b_, np.nan))),
            max_abs_diff=num(np.max(np.abs(a - b_))),
            median_seed_std=num(np.median(s_)),
            median_abs_analytic=num(np.median(np.abs(a))),
            corr=num(np.corrcoef(a, b_)[0, 1]),
        )

    # ---- Fisher / marginal ------------------------------------------------ #
    err_models = {
        "measured": err,
        "measured_or_flat0.43": np.where(err < 1e8, err, 0.0043),
        "flat_0.0043_all20": np.full(NCELL, 0.0043),
        "flat_0.00353_all20": np.full(NCELL, 0.00353),
        "flat_0.01": np.full(NCELL, 0.01),
        "measured_plus_2pct": np.sqrt(np.where(err < 1e8, err, 0.0043) ** 2 + 0.02 ** 2),
    }
    Jsources = {
        "num_npz": (J_npz, w_npz),
        "analytic_theta0": (J_d, w_d),
        "analytic_fitted": (J_df, w_df),
        "analytic_truthsample": (J_t, w_t),
    }
    fisher_tab = {}
    for js, (Jx, wx) in Jsources.items():
        Jnx = Jx * THETA0 / wx[:, None]
        fisher_tab[js] = {}
        for en, e in err_models.items():
            fisher_tab[js][en] = dump(fisher_stats(Jnx, e))
    # subsets that drop / keep the 40-200 cells, per-cell errors
    subset_fisher = {}
    for js, (Jx, wx) in Jsources.items():
        Jnx = Jx * THETA0 / wx[:, None]
        for nm, sel in (("all20", np.ones(NCELL, bool)),
                        ("no_40_200", np.array([c["ip"] != 4 for c in cells])),
                        ("only_40_200", np.array([c["ip"] == 4 for c in cells])),
                        ("19_usable", err < 1e8),
                        ("40_200_usable", np.array([c["ip"] == 4 and c["usable"] for c in cells]))):
            subset_fisher[f"{js}|{nm}|measured"] = dump(fisher_stats(Jnx[sel], err[sel]))
        sel19 = err < 1e8
        subset_fisher[f"{js}|19_usable|flat0.00353"] = dump(
            fisher_stats(Jnx[sel19], np.full(int(sel19.sum()), 0.00353)))

    # ---- exhaustive subsets ---------------------------------------------- #
    sel_table = {}
    for js in ("num_npz", "analytic_theta0", "analytic_fitted"):
        Jx, wx = Jsources[js]
        Jnx = Jx * THETA0 / wx[:, None]
        for en in ("flat_0.01", "flat_0.0043_all20", "measured"):
            for k in (4, 5):
                res = subsets_stats(Jnx, err_models[en], cells, k)
                lab = f"{js}|{en}|k{k}"
                sel_table[lab] = summarise_subsets(res, cells, k, lab)
                # the referee's absolute metric, only for the 1% flat model
                if en == "flat_0.01":
                    ra = subsets_abs(Jx, wx, cells, k)
                    sel_table[f"{js}|abs1pct|k{k}"] = summarise_subsets(
                        dict(idx=ra["idx"], vals=ra["vals"], n4=ra["n4"]), cells, k,
                        f"{js}|abs1pct|k{k}")
    # all-20 reference values for each metric
    all20 = {}
    for js in ("num_npz", "analytic_theta0", "analytic_fitted"):
        Jx, wx = Jsources[js]
        Jnx = Jx * THETA0 / wx[:, None]
        all20[js] = {}
        for en, e in err_models.items():
            all20[js][en] = dump(fisher_stats(Jnx, e))
        ra = subsets_abs(Jx, wx, cells, 4)
        Aa = Jx / (0.01 * wx)[:, None]
        F20 = Aa.T @ Aa
        all20[js]["abs1pct_worst_dir"] = num(
            1 / math.sqrt(max(np.linalg.eigvalsh(F20)[0], 1e-30)))

    # ---- assembly --------------------------------------------------------- #
    rep = dict(
        meta=dict(
            script="C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/analytic_jacobian.py",
            created=time.strftime("%Y-%m-%dT%H:%M:%S"),
            python=platform.python_version(), numpy=np.__version__,
            n_shards=len(SHARDS), n_pairs_in_window=int(n_pairs),
            mass_window=[num(M0 - WIN), num(M0 + WIN)], core_window=num(WIN_CORE),
            theta0=THETA0.tolist(), theta_fitted=TH_FIT.tolist(), s_fitted=S_FIT,
            truth_pool=int(pool["m"].size), n_per_cell=N_PER_CELL,
            jacobian_npz="C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_jacobian.npz",
            truth_replication_max_abs_diff=chk,
            J_seed5_minus_npz_max_abs=repro,
            wall_s=num(time.time() - t0),
        ),
        cells=cmp_rows,
        comparison=comp_stats,
        fisher=fisher_tab,
        fisher_subsets=subset_fisher,
        all20=all20,
        selection=sel_table,
        fd_noise=fd_noise,
        checks=dict(
            analytic_vs_npz_width_median_ratio=num(np.median(w_t / w_npz)),
            analytic_vs_npz_width_max_rel=num(np.max(np.abs(w_t / w_npz - 1))),
            raw_over_soft_width=np.array([num(x) for x in (w_raw / w_npz)]),
            core_vs_full_width_ratio=np.array([num(x) for x in (w_core / w_d)]),
            core_vs_full_J_ratio=np.array([[num(x) for x in r] for r in (J_core / J_d)]),
            data_vs_truth_width_ratio=np.array([num(x) for x in (w_d / w_t)]),
            data_vs_truth_J_ratio=np.array([[num(x) for x in r] for r in (J_d / J_t)]),
            jackknife_rel_err_J=np.array([[num(x / max(abs(j), 1e-30)) for x, j in zip(row, J_d[i])]
                                          for i, row in enumerate(Jse_d)]),
        ),
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(clean(rep), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {OUT}  ({time.time() - t0:.0f}s)")

    # console digest
    print("\n== widths / J comparison ==")
    for i, c in enumerate(cells):
        print(f" ({c['ie']},{c['ip']}) w_an {1e3 * w_d[i]:6.1f}  w_npz {1e3 * w_npz[i]:6.1f}  "
              f"J_an {np.round(J_d[i], 3)}  J_npz {np.round(J_npz[i], 3)}  "
              f"seed_std {np.round(Jstd[i], 3)}")
    print("\n== marginals % (analytic_theta0 / num_npz) ==")
    for en in err_models:
        a = fisher_tab["analytic_theta0"][en]["marginal_pct"]
        b_ = fisher_tab["num_npz"][en]["marginal_pct"]
        print(f" {en:24s} an " + " ".join(f"{x:8.2f}" for x in a)
              + "   num " + " ".join(f"{x:8.2f}" for x in b_))
    print("\n== finite-difference noise (eta/phi columns) ==")
    print(f" single-seed rel. noise  s_eta {fd_noise['single_seed_rel_noise']['s_eta']:.2f} "
          f" s_phi {fd_noise['single_seed_rel_noise']['s_phi']:.2f}")
    print(f" mean(8 seeds)/analytic s_eta {fd_noise['mean_over_analytic']['s_eta']:.2f} "
          f" s_phi {fd_noise['mean_over_analytic']['s_phi']:.2f}")
    print(f" npz/analytic           s_eta {fd_noise['npz_over_analytic']['s_eta']:.2f} "
          f" s_phi {fd_noise['npz_over_analytic']['s_phi']:.2f}")

    print("\n== selection (k=4) ==")
    for lab in ("num_npz|abs1pct|k4", "analytic_theta0|abs1pct|k4",
                "num_npz|measured|k4", "analytic_theta0|measured|k4"):
        s = sel_table[lab]
        print(f" {lab:32s} best {s['best']:.3e} median {s['median']:.3e} "
              f"best_cells {s['best_cells']} groups "
              + " ".join(f"{g}:{v['median']:.2e}" for g, v in sorted(s['groups'].items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
