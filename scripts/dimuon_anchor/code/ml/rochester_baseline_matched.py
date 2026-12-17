"""Matched-protocol Rochester-family baseline.

What changes relative to code/ml/rochester_baseline.py
    * fit only the 12 common J/psi cells (|eta| bins 0-3, pT 5-40 GeV), with an
      assertion that the cell set is exactly code/ml/protocol.COMMON_CELLS;
    * bin simulated pairs by RECONSTRUCTED |eta| and pT, as the network does,
      with the same 1500-pair threshold;
    * keep the peak-position term with s_mu = 45 MeV and W_mu = 1;
    * state explicitly that the family has no mean residual: the response is a
      symmetric per-muon smearing, so the per-component mean hinge used by the
      network is identically zero for this family (up to MC noise).  It is not
      fitted and cannot change the comparison.

Scoring is done on the 20 held-out Table I slices (10 psi(2S) + 10 Upsilon(1S))
with two estimators:
    * soft-core width (the training estimator);
    * the delivered histogram fit (Gaussian + quadratic background on the mass
      histogram, simulated histogram rescaled to the data signal yield).

The script also scores the old published protocol (14 cells, truth binning,
sigma_meas normalisation) from the existing artifact, so the two protocols sit
side by side.

Run:
  python code/ml/rochester_baseline_matched.py [--seeds 11,12,13,14,15]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from measure_anchor import ETA_EDGES, PT_EDGES  # noqa: E402
from ml.fit_anchors_v2 import TruthMixture  # noqa: E402
from ml import fsr as fsr_mod  # noqa: E402
from ml.neural_response import soft_core_sigma  # noqa: E402
from ml.protocol import COMMON_CELLS, assert_common_cells  # noqa: E402
from ml.rochester_baseline import (F_TAIL, TAIL_K, BAND, TOL,  # noqa: E402
                                   anchor_bins as old_anchor_bins,
                                   losses as old_losses,
                                   truth_binned as old_truth_binned)
from ml.validate_perbin import fit_peak  # noqa: E402
from ml.hist_estimator import global_cb_tail, hist_width_ratio  # noqa: E402
from otus_core import RESONANCES  # noqa: E402
from validate_hist import ANCHOR_FIT  # noqa: E402

SUMMARY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json"
HISTS = Path(r"D:\otus_program_data\dimuon_anchor\hists") / "anchor_mass_hists.npz"
BB = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "baseline_benchmark.json"
SER = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "same_estimator_rerun.json"
OLD = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "rochester_baseline.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "protocol_matched_benchmark.json"
N_TRUTH = 60_000
THRESHOLD = 1500
MU_ERR = 0.045
ETA_T = np.asarray(ETA_EDGES, dtype=np.float64)
PT_T = np.asarray(PT_EDGES, dtype=np.float64)


def _cell_index(c):
    return int(c[0]) * (len(PT_T) - 1) + int(c[1])


def _cells_from_reco(eta1, eta2, pt1, pt2):
    abseta = 0.5 * (np.abs(eta1) + np.abs(eta2))
    apt = 0.5 * (pt1 + pt2)
    ie = np.clip(np.searchsorted(ETA_T, abseta, side="right") - 1, 0, len(ETA_T) - 2)
    ip = np.clip(np.searchsorted(PT_T, apt, side="right") - 1, 0, len(PT_T) - 2)
    return ie, ip


def _smear(tm, p, rng):
    """Family response; returns mass and reconstructed per-muon kinematics."""
    a0, slope, b, s_e, s_p = p
    mu2 = 0.1056583755 ** 2
    out = []
    for pt, eta, phi in ((tm.pt1, tm.eta1, tm.phi1), (tm.pt2, tm.eta2, tm.phi2)):
        pt = pt.numpy().astype(np.float64)
        eta = eta.numpy().astype(np.float64)
        phi = phi.numpy().astype(np.float64)
        sig = np.sqrt((a0 * (1.0 + slope * eta * eta)) ** 2 + (b * pt) ** 2)
        core = rng.normal(0.0, 1.0, size=pt.size)
        tail = rng.normal(0.0, 1.0, size=pt.size)
        pick = rng.random(pt.size) < F_TAIL
        eps = np.where(pick, TAIL_K * sig * tail, sig * core)
        out.append((pt * (1.0 + eps),
                    eta + rng.normal(0.0, s_e, size=pt.size),
                    phi + rng.normal(0.0, s_p, size=pt.size)))
    (p1, e1, f1), (p2, e2, f2) = out
    px1, py1, pz1 = p1 * np.cos(f1), p1 * np.sin(f1), p1 * np.sinh(e1)
    px2, py2, pz2 = p2 * np.cos(f2), p2 * np.sin(f2), p2 * np.sinh(e2)
    e1v = np.sqrt(px1 ** 2 + py1 ** 2 + pz1 ** 2 + mu2)
    e2v = np.sqrt(px2 ** 2 + py2 ** 2 + pz2 ** 2 + mu2)
    m2 = (e1v + e2v) ** 2 - (px1 + px2) ** 2 - (py1 + py2) ** 2 - (pz1 + pz2) ** 2
    m = np.sqrt(np.clip(m2, 1e-8, None))
    ie, ip = _cells_from_reco(e1, e2, p1, p2)
    return m, ie * (len(PT_T) - 1) + ip, (e1, p1, e2, p2)


def _anchor(region):
    summ = json.loads(SUMMARY.read_text(encoding="utf-8"))
    out = {}
    for s in summ["regions"][region]["slices"]:
        f = s.get("fit")
        if not s.get("usable") or not f or "sigma" not in f:
            continue
        ie = int(np.clip(np.searchsorted(ETA_T, 0.5 * sum(s["abseta"]), side="right") - 1,
                         0, len(ETA_T) - 2))
        ip = int(np.clip(np.searchsorted(PT_T, 0.5 * sum(s["apt"]), side="right") - 1,
                         0, len(PT_T) - 2))
        out[(ie, ip)] = {"sigma": float(f["sigma"]), "mu": float(f["mu"]),
                         "yield": float(f.get("yield_events", 0.0))}
    return out


def _data_hist(region):
    hz = np.load(HISTS)
    h = hz[f"h_{region}"]
    edges = hz[f"m_edges_{region}"]
    centers = 0.5 * (edges[:-1] + edges[1:])
    m0 = RESONANCES[region].mass
    fit_w = ANCHOR_FIT[region]
    out = {}
    for ie in range(len(ETA_T) - 1):
        for ip in range(len(PT_T) - 1):
            hd = h[:, ie, ip].astype(np.float64)
            if hd.sum() < 300:
                continue
            fd = fit_peak(hd, centers, *fit_w, m0)
            if fd is None:
                continue
            nb = hd.size
            kk = max(3, int(0.15 * nb))
            bkg = float(np.median(np.r_[hd[:kk], hd[-kk:]]))
            signal = fd["A"] * fd["sigma"] * np.sqrt(2 * np.pi) / fd["binw"]
            out[(ie, ip)] = {"fd": fd, "bkg": bkg, "signal": signal,
                             "edges": edges, "centers": centers, "hd": hd}
    return out


def _hist_ratio(m, dh, m0, region, hist_bkg, hist_shape, cb_tail):
    if hist_shape == "cb" and cb_tail is None:
        return None
    res = hist_width_ratio(m, dh["hd"], dh["edges"], region,
                           bkg=hist_bkg, shape=hist_shape,
                           fit_window=ANCHOR_FIT[region], cb_tail=cb_tail)
    return None if res is None else float(res["ratio"])


def _loss(p, tm, targets, seed):
    rng = np.random.default_rng(seed)
    m, flat, _ = _smear(tm, p, rng)
    total = 0.0
    used = 0
    for b in COMMON_CELLS:
        sel = flat == _cell_index(b)
        n = int(sel.sum())
        if n < THRESHOLD:
            continue
        s, mu = soft_core_sigma(torch.as_tensor(m[sel], dtype=torch.float32), tm.mass)
        t = targets[b]
        total += float(np.log(float(s) / t["sigma"]) ** 2
                       + ((float(mu) - t["mu"]) / MU_ERR) ** 2)
        used += 1
    if used != len(COMMON_CELLS):
        return 1e6, used
    return total / used, used


def _score(p, seed, heldout, summary_sigmas, data, truths,
           hist_bkg, hist_shape, cb_tails):
    rows = []
    for region, cells in heldout.items():
        tm = truths[region]
        rng = np.random.default_rng(seed)
        m, flat, _ = _smear(tm, p, rng)
        for b in cells:
            sel = flat == _cell_index(b)
            n = int(sel.sum())
            if n < THRESHOLD:
                rows.append({"region": region, "ieta": b[0], "ipt": b[1],
                             "n_sim": n, "soft_fit": None, "hist_fit": None})
                continue
            s, _ = soft_core_sigma(torch.as_tensor(m[sel], dtype=torch.float32), tm.mass)
            dh = data[region].get(b)
            rows.append({
                "region": region, "ieta": b[0], "ipt": b[1], "n_sim": n,
                "sigma_sim_soft_MeV": float(s) * 1000,
                "sigma_data_fit_MeV": (dh["fd"]["sigma"] * 1000) if dh else None,
                "soft_fit": (float(s) / dh["fd"]["sigma"]) if dh else None,
                "soft_summary": float(s) / summary_sigmas[region][b],
                "hist_fit": (_hist_ratio(m[sel], dh, tm.mass, region,
                                         hist_bkg, hist_shape,
                                         cb_tails.get(region)) if dh else None),
            })
    return rows


def _stats(rows, key):
    rs = [r[key] for r in rows if r.get(key) is not None]
    if not rs:
        return {"n": 0, "pass": 0, "median_abs_log": None, "mean_log_sq": None}
    lr = np.abs(np.log(np.asarray(rs)))
    dev = np.abs(np.asarray(rs) - 1.0)
    return {"n": len(rs), "pass": int(np.sum(dev <= BAND)),
            "pass_fraction": float(np.mean(dev <= BAND)),
            "median_abs_log": float(np.median(lr)),
            "mean_log_sq": float(np.mean(lr ** 2))}


def _paired(rows, net_rows, key):
    """Family minus network, paired over cells, 4000 bootstrap + exact McNemar."""
    keys = [(r["region"], r["ieta"], r["ipt"]) for r in rows]
    fam = {(r["region"], r["ieta"], r["ipt"]): r[key] for r in rows}
    net = {(r["region"], r["ieta"], r["ipt"]): r[key] for r in net_rows}
    common = [k for k in keys if fam.get(k) is not None and net.get(k) is not None]
    f_pass = np.array([abs(fam[k] - 1.0) <= BAND for k in common], dtype=float)
    n_pass = np.array([abs(net[k] - 1.0) <= BAND for k in common], dtype=float)
    f_lr = np.abs(np.log(np.array([fam[k] for k in common])))
    n_lr = np.abs(np.log(np.array([net[k] for k in common])))
    d_pass = f_pass - n_pass
    d_mse = f_lr ** 2 - n_lr ** 2
    rng = np.random.default_rng(20261106)
    bp, bm = [], []
    for _ in range(4000):
        idx = rng.integers(0, len(common), len(common))
        bp.append(float(np.mean(d_pass[idx])))
        bm.append(float(np.mean(d_mse[idx])))
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    # exact McNemar on discordant pairs: family pass, network fail
    b = int(np.sum((f_pass == 1) & (n_pass == 0)))
    c = int(np.sum((f_pass == 0) & (n_pass == 1)))
    pval = float(stats.binomtest(b, b + c, 0.5).pvalue) if (b + c) else 1.0
    return {"n_cells": len(common), "discordant_family_only": b,
            "discordant_network_only": c, "mcnemar_p": pval,
            "delta_pass_fraction_family_minus_network": {
                "median": float(np.median(bp)), "ci95": q(bp)},
            "delta_mean_log_sq_family_minus_network": {
                "median": float(np.median(bm)), "ci95": q(bm)}}


def _network_rows():
    ser = json.loads(SER.read_text(encoding="utf-8"))
    soft, hist = [], []
    for r in ser["rows"]:
        if r["region"] not in ("psi2s", "ups1s"):
            continue
        key = {"region": r["region"], "ieta": r["ieta"], "ipt": r["ipt"]}
        soft.append({**key, "soft_fit": r["ratio_soft_fit"]})
        hist.append({**key, "hist_fit": r["ratio_fit_fit"]})
    return soft, hist


def _seed_scatter():
    """20-slice pass counts from the 40 archived seed40 closure runs."""
    root = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"
    runs = []
    for p in sorted(root.glob("closure_seed40_*/hist_validation.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        rows = [r for reg in ("psi2s", "ups1s")
                for r in d.get("regions", {}).get(reg, {}).get("rows", [])]
        if len(rows) != 20:
            continue
        lr = np.abs(np.log(np.array([r["ratio"] for r in rows])))
        dev = np.abs(np.array([r["ratio"] for r in rows]) - 1.0)
        runs.append({"tag": p.parent.name, "n": int(dev.size),
                     "pass": int(np.sum(dev <= BAND)),
                     "median_abs_log": float(np.median(lr)),
                     "mean_log_sq": float(np.mean(lr ** 2))})
    return {"n_available": len(runs), "source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_seed40_*/hist_validation.json",
            "estimator": "delivered histogram fit", "runs": runs,
            "pass_median": float(np.median([r["pass"] for r in runs])) if runs else None,
            "pass_min": int(min(r["pass"] for r in runs)) if runs else None,
            "pass_max": int(max(r["pass"] for r in runs)) if runs else None,
            "mean_log_sq_median": float(np.median([r["mean_log_sq"] for r in runs])) if runs else None}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="11,12,13,14,15")
    ap.add_argument("--maxiter", type=int, default=900)
    ap.add_argument("--n-truth", type=int, default=N_TRUTH)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--fsr-kernel", default=None,
                    help="optional FSR kernel JSON applied to the data-built truth; "
                         "default off reproduces the previous fit")
    ap.add_argument("--hist-bkg", choices=("flat", "fitted"), default="flat",
                    help="background treatment for the histogram width ratio")
    ap.add_argument("--hist-shape", choices=("gauss", "cb"), default="gauss",
                    help="peak line shape for the histogram width ratio")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    t0 = time.time()

    bins = {r: _anchor(r) for r in ("jpsi", "psi2s", "ups1s")}
    fit_targets = {b: bins["jpsi"][b] for b in COMMON_CELLS}
    assert_common_cells(fit_targets.keys())
    data = {r: _data_hist(r) for r in ("psi2s", "ups1s")}
    cb_tails = {}
    if args.hist_shape == "cb":
        hz = np.load(HISTS)
        for _r in ("jpsi", "psi2s", "ups1s", "ups2s", "z"):
            if f"h_{_r}" not in hz:
                continue
            _g = global_cb_tail(hz[f"h_{_r}"], hz[f"m_edges_{_r}"], _r)
            if _g is not None:
                cb_tails[_r] = _g
        if any((_r not in cb_tails) for _r in ("psi2s", "ups1s")):
            print("hist-shape=cb: missing global CB tail for a scored region",
                  flush=True)
    bb = json.loads(BB.read_text(encoding="utf-8"))
    common = {r: [(x["ieta"], x["ipt"]) for x in bb["cells"]["roch-full"][r]]
              for r in ("psi2s", "ups1s")}
    print("common cells:", {r: len(c) for r, c in common.items()})
    print("building truth samples ...")
    _fsr = fsr_mod.load_kernel(args.fsr_kernel) if args.fsr_kernel else None
    truths = {r: TruthMixture(r, args.n_truth, 0, "cpu", fsr_kernel=_fsr)
              for r in ("jpsi", "psi2s", "ups1s")}
    heldout = {r: common[r] for r in common}
    summary_sigmas = {r: {(ie, ip): bins[r][(ie, ip)]["sigma"]
                          for ie, ip in common[r]} for r in common}

    x0 = np.array([0.007, 0.15, 1.0e-4, 2.0e-4, 3.0e-4])
    starts = (x0, x0 * np.array([1.5, 0.5, 0.5, 1.0, 1.0]),
              x0 * np.array([0.6, 2.0, 2.0, 1.0, 1.0]))
    names = ("a0", "eta_slope", "b_per_GeV", "sigma_eta", "sigma_phi")

    fits, scores = [], []
    for seed in seeds:
        def obj(p):
            if min(p[0], p[2]) <= 0 or p[3] < 0 or p[4] < 0:
                return 1e6
            return _loss(p, truths["jpsi"], fit_targets, seed)[0]
        best = None
        for trial in starts:
            r = optimize.minimize(obj, trial, method="Nelder-Mead",
                                  options={"maxiter": args.maxiter,
                                           "xatol": 1e-7, "fatol": 1e-9})
            if best is None or r.fun < best.fun:
                best = r
        p = best.x
        train = []
        rng = np.random.default_rng(seed)
        m, flat, _ = _smear(truths["jpsi"], p, rng)
        for b in COMMON_CELLS:
            sel = flat == _cell_index(b)
            s, _ = soft_core_sigma(torch.as_tensor(m[sel], dtype=torch.float32),
                                   truths["jpsi"].mass)
            train.append(float(s) / bins["jpsi"][b]["sigma"])
        fits.append({"seed": seed, "params": dict(zip(names, map(float, p))),
                     "loss_per_cell": float(best.fun),
                     "train_ratio_median": float(np.median(train)),
                     "train_residual_median_pct": float(np.median(np.abs(np.array(train) - 1)) * 100),
                     "train_residual_max_pct": float(np.max(np.abs(np.array(train) - 1)) * 100)})
        rows = _score(p, seed, heldout, summary_sigmas, data, truths,
                      args.hist_bkg, args.hist_shape, cb_tails)
        scores.append(rows)
        print(f"seed {seed}: p=" + ", ".join(f"{v:.4g}" for v in p)
              + f" loss={best.fun:.6f} soft={_stats(rows,'soft_fit')['pass']}/20"
              + f" hist={_stats(rows,'hist_fit')['pass']}/20 t={time.time()-t0:.0f}s",
              flush=True)

    soft_stats = [_stats(r, "soft_fit") for r in scores]
    hist_stats = [_stats(r, "hist_fit") for r in scores]
    # representative run: median pass count, tie broken by mean log^2
    def rep(st):
        order = sorted(range(len(st)), key=lambda i: (st[i]["pass"], -st[i]["mean_log_sq"]))
        return order[len(order) // 2]
    isoft, ihist = rep(soft_stats), rep(hist_stats)
    net_soft, net_hist = _network_rows()

    paired = {}
    for tag, idx, key, net in (("soft_fit", isoft, "soft_fit", net_soft),
                               ("hist_fit", ihist, "hist_fit", net_hist)):
        per_seed = [_paired(r, net, key) for r in scores]
        paired[tag] = {"representative_seed": seeds[scores.index(scores[idx])],
            "per_seed": per_seed,
            "median_delta_pass": float(np.median([x["delta_pass_fraction_family_minus_network"]["median"] for x in per_seed])),
            "median_delta_log_sq": float(np.median([x["delta_mean_log_sq_family_minus_network"]["median"] for x in per_seed])),
            "mcnemar_p_median": float(np.median([x["mcnemar_p"] for x in per_seed]))}
        print(f"paired {tag}: delta_pass="
              f"{paired[tag]['median_delta_pass']:+.3f} "
              f"delta_log2={paired[tag]['median_delta_log_sq']:+.5f} "
              f"p_med={paired[tag]['mcnemar_p_median']:.3f}")

    # old published protocol: 14-cell fit, truth binning, sigma_meas denominator
    old = json.loads(OLD.read_text(encoding="utf-8"))
    p_old = np.array([old["params"][n] for n in names])
    old_tb = {r: old_truth_binned(r) for r in ("psi2s", "ups1s")}
    old_bins = {r: old_anchor_bins(r) for r in ("psi2s", "ups1s")}
    old_rows = []
    for r in ("psi2s", "ups1s"):
        for k, ss, _, sm, _ in old_losses(r, old_bins[r], old_tb[r], p_old,
                                          np.random.default_rng(23)):
            if k in heldout[r]:
                old_rows.append({"region": r, "ieta": k[0], "ipt": k[1],
                                 "soft_summary": float(ss / sm)})
    old_stats = _stats(old_rows, "soft_summary")

    nd = _seed_scatter()
    print(f"network seed scatter: {nd['n_available']} archived runs, "
          f"pass {nd['pass_min']}-{nd['pass_max']} median {nd['pass_median']}")

    def summarize(st, rows, key):
        return {"per_seed": st,
                "pass_median": float(np.median([x["pass"] for x in st])),
                "pass_min": int(min(x["pass"] for x in st)),
                "pass_max": int(max(x["pass"] for x in st)),
                "median_abs_log_median": float(np.median([x["median_abs_log"] for x in st])),
                "mean_log_sq_median": float(np.median([x["mean_log_sq"] for x in st])),
                "representative_cells": [r for r in rows if r.get(key) is not None]}

    rep_doc = {
        "protocol": {
            "fit_cells": len(COMMON_CELLS),
            "fit_cell_set": [list(c) for c in COMMON_CELLS],
            "binning": "reconstructed mean |eta| and mean pT, 1500-pair threshold",
            "peak_term": "W_mu * ((mu_sim - mu_meas)/0.045)^2, W_mu = 1",
            "mean_hinge": "identically zero for the family (symmetric smearing); not fitted",
            "tail": {"f": F_TAIL, "ladder": TAIL_K},
            "estimators": ["soft-core width", "delivered histogram fit"],
            "truth": "TruthMixture of observed J/psi pairs, rebuilt at the PDG mass",
            "n_truth": N_TRUTH, "seeds": seeds,
        },
        "fits": fits,
        "soft": summarize(soft_stats, scores[isoft], "soft_fit"),
        "hist": summarize(hist_stats, scores[ihist], "hist_fit"),
        "table1_family": {
            "soft_representative_seed": seeds[scores.index(scores[isoft])],
            "soft": soft_stats[isoft],
            "hist_representative_seed": seeds[scores.index(scores[ihist])],
            "hist": hist_stats[ihist],
        },
        "table1_network": {
            "soft": _stats(net_soft, "soft_fit"),
            "hist": _stats(net_hist, "hist_fit"),
        },
        "paired": paired,
        "network_seed_scatter": nd,
        "training_residual": {
            "family_median_pct": float(np.median([f["train_residual_median_pct"] for f in fits])),
            "family_max_pct": float(np.median([f["train_residual_max_pct"] for f in fits])),
            "network_median_pct": 0.47,
            "network_source": "paper Table I / Section III C (delivered checkpoint)",
        },
        "old_published_version": {
            "protocol": "14-cell fit, truth-bin binning, sigma_meas denominator",
            "source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/rochester_baseline.json (params) rescored on the 20 held-out cells",
            "soft": old_stats,
        },
    }
    if args.hist_bkg != "flat" or args.hist_shape != "gauss":
        rep_doc["estimator"] = {"bkg": args.hist_bkg, "shape": args.hist_shape,
                                "cb_tails": {k: {"alpha": v["alpha"], "n": v["n"],
                                                 "converged": v["converged"]}
                                             for k, v in cb_tails.items()}}
    Path(args.out).write_text(json.dumps(rep_doc, indent=1) + "\n", encoding="utf-8")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
