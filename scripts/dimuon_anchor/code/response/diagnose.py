"""Calibration diagnostics for the learned response model R(y|x) -- the only
evidence that can make the model trustworthy.

All "truth" here is the SYNTHETIC detector's paired response (see data.py);
nothing here is real paired data.

Outputs (in results/response/diagnostics/<run_id>/):
  diagnostics.json   every number
  report.txt         human report, FAILURES FIRST
  figs/*.png         PIT, coverage, residual comparison, correlations, sigma_m

Command:
  python code/response/diagnose.py --run mdn_gauss_n120k_s0 --n-test 120000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from otus_core.detector import DetectorConfig
from otus_core.metrics import ks_1d, mre, tail_ratio, wasserstein_1d
from response import anchor_check as AC
from response.data import (TruthSpec, core_sigma, make_pairs, reco_dimuon_mass,
                           respond_pairs, sample_resonance_pairs)
from response.model import ResponseModel

ROOT = Path(__file__).resolve().parents[2]
RES = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "response"
RUNS = RES / "runs"
DIAG = RES / "diagnostics"

PT_EDGES = np.array([3.2, 5.0, 8.0, 15.0, 40.0, 150.0])
ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.5])
LEVELS = (0.68, 0.95, 0.99)


# --------------------------------------------------------------------------- #
# generic statistics
# --------------------------------------------------------------------------- #
def pit_stats(u: np.ndarray, nbins: int = 20) -> dict:
    u = np.asarray(u, float)
    u = u[np.isfinite(u)]
    n = u.size
    counts, _ = np.histogram(u, bins=nbins, range=(0.0, 1.0))
    exp = n / nbins
    chi2 = float(((counts - exp) ** 2 / exp).sum())
    ks = float(stats.kstest(u, "uniform").statistic) if n > 10 else float("nan")
    return {"n": int(n), "chi2": chi2, "ndf": nbins - 1, "chi2_ndf": chi2 / (nbins - 1),
            "ks_uniform": ks, "mean": float(u.mean()), "std": float(u.std()),
            "max_abs_bin_dev": float(np.max(np.abs(counts / n - 1.0 / nbins))),
            "counts": counts.tolist()}


def coverage_from_pit(u: np.ndarray, level: float) -> float:
    lo, hi = 0.5 * (1.0 - level), 0.5 * (1.0 + level)
    m = np.isfinite(u)
    return float(((u[m] >= lo) & (u[m] <= hi)).mean())


def bucket_masks(pt: np.ndarray, eta: np.ndarray,
                 pt_edges=PT_EDGES, eta_edges=ETA_EDGES):
    ipt = np.clip(np.searchsorted(pt_edges, pt, side="right") - 1, 0, len(pt_edges) - 2)
    aeta = np.abs(eta)
    iet = np.clip(np.searchsorted(eta_edges, aeta, side="right") - 1, 0, len(eta_edges) - 2)
    return ipt, iet


def per_bucket(fn, ipt, iet, npt=len(PT_EDGES) - 1, net=len(ETA_EDGES) - 1) -> dict:
    out = {}
    for i in range(npt):
        for j in range(net):
            m = (ipt == i) & (iet == j)
            if m.sum() < 200:
                continue
            try:
                out[f"pt{i}_eta{j}"] = fn(m)
            except Exception:
                continue
    return out


def corr(a, b) -> float:
    a = np.asarray(a, float); b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float("nan")


def w1_over_width(obs, sim) -> float:
    obs = np.asarray(obs, float); obs = obs[np.isfinite(obs)]
    sim = np.asarray(sim, float); sim = sim[np.isfinite(sim)]
    if obs.size < 100 or sim.size < 100:
        return float("nan")
    width = np.subtract(*np.quantile(obs, [0.84, 0.16]))
    w = wasserstein_1d(obs, sim)
    return float(w / width) if width > 0 else float("nan")


# --------------------------------------------------------------------------- #
# anchor / sigma_m comparison
# --------------------------------------------------------------------------- #
def _pair_tail_corr(frac: float, k: float) -> float:
    """Pair-level (two-muon) tail correction: tail if either muon is in the tail."""
    f_eff = 1.0 - (1.0 - float(frac)) ** 2
    return AC._core_correction(f_eff, k)


def sigma_table_from_reco(reco: dict, m_truth: np.ndarray, name: str,
                          corr: float, eta_bins=None) -> dict:
    m_rec = reco_dimuon_mass(reco, "_reco")
    dm = (m_rec - m_truth) / m_truth
    abs_eta = 0.5 * (np.abs(reco["eta1_reco"]) + np.abs(reco["eta2_reco"]))
    apt = 0.5 * (reco["pt1_reco"] + reco["pt2_reco"])
    sel = (reco["pass1"] & reco["pass2"]
           & (np.abs(reco["eta1_reco"]) < 2.4) & (np.abs(reco["eta2_reco"]) < 2.4)
           & (reco["pt1_reco"] > 3.5) & (reco["pt2_reco"] > 3.5))
    out = {"n_selected": int(sel.sum()),
           "sigma_inclusive_mev": float(core_sigma(dm[sel]) * corr * m_truth[0] * 1000.0)
           if sel.sum() > 200 else float("nan"), "eta_slices": []}
    if eta_bins is not None and name == "jpsi":
        for lo, hi, tgt in eta_bins:
            m = sel & (abs_eta >= lo) & (abs_eta < hi) & (apt >= AC.APT_WINDOW[0]) & (apt < AC.APT_WINDOW[1])
            if m.sum() < 1000:
                out["eta_slices"].append({"eta": [lo, hi], "n": int(m.sum()),
                                          "sigma_mev": float("nan"), "anchor_mev": tgt})
                continue
            s = float(core_sigma(dm[m]) * corr * m_truth[0] * 1000.0)
            out["eta_slices"].append({"eta": [lo, hi], "n": int(m.sum()), "sigma_mev": s,
                                      "anchor_mev": tgt, "ratio": s / tgt})
    return out


def model_reco_from_truth(model, truth: dict, device: str) -> dict:
    n = truth["pt1"].size
    x = np.stack([np.concatenate([truth["pt1"], truth["pt2"]]),
                  np.concatenate([truth["eta1"], truth["eta2"]]),
                  np.concatenate([truth["phi1"], truth["phi2"]]),
                  np.concatenate([truth["q1"], truth["q2"]])], axis=1)
    with torch.no_grad():
        y = model.sample(torch.as_tensor(x, dtype=torch.float32).to(device), n=1)[0]
    y = y.cpu().numpy()
    return {"pt1_reco": y[:n, 0], "eta1_reco": y[:n, 1], "phi1_reco": y[:n, 2],
            "pt2_reco": y[n:, 0], "eta2_reco": y[n:, 1], "phi2_reco": y[n:, 2],
            "pass1": np.ones(n, bool), "pass2": np.ones(n, bool)}


# --------------------------------------------------------------------------- #
# plotting
# --------------------------------------------------------------------------- #
def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def make_plots(run_dir, u, ipt, iet, truth, model_r, corr_t, corr_m, pit_bucket,
               sig_table, levels_cov, device):
    fig_dir = run_dir / "figs"
    names = ["a", "b", "c"]
    # PIT
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for k in range(3):
        ax = axes[k]
        c, _ = np.histogram(u[:, k], bins=20, range=(0, 1))
        ax.bar((np.arange(20) + 0.5) / 20, c, width=0.045, color="#3b6ea5")
        ax.axhline(u.shape[0] / 20, color="crimson", ls="--", lw=1)
        ax.set_title(f"PIT {names[k]}  $\\chi^2$/ndf={pit_bucket['global'][names[k]]['chi2_ndf']:.1f}")
        ax.set_xlabel("u"); ax.set_ylabel("count")
    _save(fig, fig_dir / "fig_pit.png")
    # PIT vs pT (u_a mean per pt bucket, all eta)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    for k in range(3):
        ax = axes[k]
        for i in range(len(PT_EDGES) - 1):
            m = ipt == i
            if m.sum() > 100:
                ax.scatter(np.mean(np.log(truth["pt"][m])), u[m, k].mean(),
                           s=40, label=f"pT[{PT_EDGES[i]:.0f},{PT_EDGES[i+1]:.0f})")
        ax.axhline(0.5, color="crimson", ls="--", lw=1)
        ax.set_title(f"mean PIT {names[k]} vs log pT"); ax.set_xlabel("mean log pT")
        ax.set_ylabel("mean u"); ax.legend(fontsize=6)
    _save(fig, fig_dir / "fig_pit_vs_pt.png")
    # coverage
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    for k in range(3):
        ax = axes[k]
        nominal = np.array([l for l, _ in levels_cov[names[k]]])
        actual = np.array([v for _, v in levels_cov[names[k]]])
        ax.plot([0.6, 1.0], [0.6, 1.0], "k--", lw=1)
        ax.scatter(nominal, actual, label="actual")
        for p, q in zip(nominal, actual):
            ax.annotate(f"{q:.3f}", (p, q), textcoords="offset points", xytext=(4, -8), fontsize=7)
        ax.set_xlabel("nominal"); ax.set_ylabel("actual"); ax.set_title(f"coverage {names[k]}")
    _save(fig, fig_dir / "fig_coverage.png")
    # residual comparison (log tails)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for k in range(3):
        ax = axes[k]
        bins = np.linspace(-0.15, 0.15, 121) if k == 0 else np.linspace(-6e-3, 6e-3, 121) if k == 1 else np.linspace(-8e-3, 8e-3, 121)
        ax.hist(truth[names[k]], bins=bins, density=True, histtype="step", lw=1.4, label="synthetic truth")
        ax.hist(model_r[:, k], bins=bins, density=True, histtype="step", lw=1.4, label="model")
        ax.set_yscale("log"); ax.set_title(f"residual {names[k]}"); ax.legend(fontsize=7)
    _save(fig, fig_dir / "fig_residuals.png")
    # correlation matrices
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    for ax, mat, title in zip(axes, [corr_t, corr_m, np.asarray(corr_m) - np.asarray(corr_t)],
                              ["synthetic truth", "model", "model - truth"]):
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.5, vmax=0.5)
        ax.set_xticks(range(3)); ax.set_yticks(range(3))
        ax.set_xticklabels(names); ax.set_yticklabels(names)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{mat[i, j]:+.3f}", ha="center", va="center", fontsize=7)
        ax.set_title(title)
    fig.colorbar(im, ax=axes, shrink=0.8)
    _save(fig, fig_dir / "fig_corr.png")
    # sigma_m anchor comparison
    jt = AC.ANCHORS["jpsi"]["eta_bins"]
    rows = [f"J/psi |eta|{lo:.1f}-{hi:.1f}: anchor {t:.0f}" for lo, hi, t in jt] + \
           [f"{k}: anchor {AC.ANCHORS[k]['inclusive']:.0f} MeV" for k in ("psi2s", "ups1s", "z")]
    vals = [s.get("sigma_mev", np.nan) for s in sig_table.get("jpsi", {}).get("eta_slices", [])]
    vals += [sig_table.get(k, {}).get("sigma_inclusive_mev", np.nan) for k in ("psi2s", "ups1s", "z")]
    if len(vals) == len(rows):
        fig, ax = plt.subplots(figsize=(9, 3.8))
        xpos = np.arange(len(rows))
        ax.bar(xpos - 0.2, [v for v in vals], width=0.4, label="model")
        anchors = [t for _, _, t in jt] + [AC.ANCHORS[k]["inclusive"] for k in ("psi2s", "ups1s", "z")]
        ax.bar(xpos + 0.2, anchors, width=0.4, label="real-data anchor")
        ax.set_xticks(xpos); ax.set_xticklabels(rows, rotation=20, ha="right", fontsize=7)
        ax.set_ylabel("sigma_m [MeV]"); ax.legend(fontsize=8)
        ax.set_title("model dimuon mass resolution vs real-data anchor")
        _save(fig, fig_dir / "fig_sigma_m.png")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n-test", type=int, default=120_000)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=987654)
    args = ap.parse_args()
    t0 = time.time()
    run_dir = RUNS / args.run
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = ResponseModel.load(run_dir / "model.pt").to(device).eval()
    det_cfg = DetectorConfig.from_dict(cfg["detector"])
    truth_spec = TruthSpec.from_dict(cfg["truth"])
    n_test = int(args.n_test)

    # ---------------- held-out synthetic paired test set ---------------- #
    te = make_pairs(det_cfg, truth_spec, n_test, seed=args.seed)
    x = np.stack([te["pt"], te["eta"], te["q"]], axis=1)
    r = np.stack([te["a"], te["b"], te["c"]], axis=1)
    ipt, iet = bucket_masks(te["pt"], te["eta"])
    print(f"[data] held-out synthetic pairs = {n_test:,}")
    u = model.conditional_pit(r, x)
    with torch.no_grad():
        x_t = torch.as_tensor(x, dtype=torch.float32).to(device)
        model_r = model.sample_resid(x_t, n=1)[0].cpu().numpy()

    # PIT
    names = ["a", "b", "c"]
    pit_global = {names[k]: pit_stats(u[:, k]) for k in range(3)}
    pit_pt = {names[k]: [] for k in range(3)}
    for i in range(len(PT_EDGES) - 1):
        m = ipt == i
        for k in range(3):
            if m.sum() > 300:
                s = pit_stats(u[m, k])
                s.update({"pt": [float(PT_EDGES[i]), float(PT_EDGES[i + 1])], "n": int(m.sum())})
                pit_pt[names[k]].append(s)
    pit_eta = {names[k]: [] for k in range(3)}
    for j in range(len(ETA_EDGES) - 1):
        m = iet == j
        for k in range(3):
            if m.sum() > 300:
                s = pit_stats(u[m, k])
                s.update({"abseta": [float(ETA_EDGES[j]), float(ETA_EDGES[j + 1])], "n": int(m.sum())})
                pit_eta[names[k]].append(s)
    worst_pt = max((s for k in pit_pt for s in pit_pt[k]), key=lambda s: s["chi2_ndf"])
    worst_eta = max((s for k in pit_eta for s in pit_eta[k]), key=lambda s: s["chi2_ndf"])
    u_corr = {"corr(u_a,u_b)": corr(u[:, 0], u[:, 1]),
              "corr(u_a,u_c)": corr(u[:, 0], u[:, 2]),
              "corr(u_b,u_c)": corr(u[:, 1], u[:, 2])}

    # coverage (exact: the central interval in y is the central band in u)
    cov = {}
    for k, nm in enumerate(names):
        cov[nm] = {f"{int(L*100)}": coverage_from_pit(u[:, k], L) for L in LEVELS}
    cov_pt = {}
    for i in range(len(PT_EDGES) - 1):
        m = ipt == i
        if m.sum() < 300:
            continue
        cov_pt[f"pt[{PT_EDGES[i]:.0f},{PT_EDGES[i+1]:.0f})"] = {
            nm: {f"{int(L*100)}": coverage_from_pit(u[m, k], L) for L in LEVELS}
            for k, nm in enumerate(names)}
    cov_eta = {}
    for j in range(len(ETA_EDGES) - 1):
        m = iet == j
        if m.sum() < 300:
            continue
        cov_eta[f"abseta[{ETA_EDGES[j]:.1f},{ETA_EDGES[j+1]:.1f})"] = {
            nm: {f"{int(L*100)}": coverage_from_pit(u[m, k], L) for L in LEVELS}
            for k, nm in enumerate(names)}
    cov_worst = max(abs(v - float(rk.rstrip("%")) / 100.0)
                    for tab in (cov_pt, cov_eta) for d in tab.values()
                    for nm, dd in d.items() for rk, v in dd.items())

    # ---------------- two-sample tests vs synthetic truth ---------------- #
    twos = {}
    for k, nm in enumerate(names):
        twos[nm] = {"ks": ks_1d(r[:, k], model_r[:, k]),
                    "w1": wasserstein_1d(r[:, k], model_r[:, k]),
                    "w1_over_width": w1_over_width(r[:, k], model_r[:, k]),
                    "tail_ratio": tail_ratio(r[:, k], model_r[:, k], frac=0.05),
                    "mre_truth": mre(r[:, k]) if k == 0 else None,
                    "mre_model": mre(model_r[:, k]) if k == 0 else None}
    twos_pt = {nm: [] for nm in names}
    for i in range(len(PT_EDGES) - 1):
        m = ipt == i
        if m.sum() < 500:
            continue
        row = {"pt": [float(PT_EDGES[i]), float(PT_EDGES[i + 1])], "n": int(m.sum())}
        for k, nm in enumerate(names):
            row[nm] = {"ks": ks_1d(r[m, k], model_r[m, k]),
                       "tail_ratio": tail_ratio(r[m, k], model_r[m, k], frac=0.05),
                       "w1_over_width": w1_over_width(r[m, k], model_r[m, k])}
        twos_pt[nm].append(row)

    # ---------------- moments / correlations / charge bias ---------------- #
    moments = {}
    for nm, k in (("a", 0), ("b", 1), ("c", 2)):
        moments[nm] = {"truth_mean": float(np.mean(r[:, k])), "model_mean": float(np.mean(model_r[:, k])),
                       "truth_std": float(np.std(r[:, k])), "model_std": float(np.std(model_r[:, k])),
                       "truth_q68": float(np.quantile(np.abs(r[:, k]), 0.68)),
                       "model_q68": float(np.quantile(np.abs(model_r[:, k]), 0.68))}
    corr_t = np.array([[corr(r[:, i], r[:, j]) for j in range(3)] for i in range(3)])
    corr_m = np.array([[corr(model_r[:, i], model_r[:, j]) for j in range(3)] for i in range(3)])
    corr_diff = {"corr(a,b)": float(corr_m[0, 1] - corr_t[0, 1]),
                 "corr(a,c)": float(corr_m[0, 2] - corr_t[0, 2]),
                 "corr(b,c)": float(corr_m[1, 2] - corr_t[1, 2])}
    # charge-dependent bias recovery (physics check: 2*q_bias = 8e-4 in the override)
    mean_a_pos = float(np.mean(r[te["q"] > 0, 0])); mean_a_neg = float(np.mean(r[te["q"] < 0, 0]))
    mean_m_pos = float(np.mean(model_r[te["q"] > 0, 0])); mean_m_neg = float(np.mean(model_r[te["q"] < 0, 0]))
    npos = int((te["q"] > 0).sum()); nneg = int((te["q"] < 0).sum())
    sig = float(np.std(r[:, 0]))
    err = sig * np.sqrt(1.0 / npos + 1.0 / nneg)
    charge = {"mean_a_qplus_truth": mean_a_pos, "mean_a_qminus_truth": mean_a_neg,
              "bias_truth": mean_a_pos - mean_a_neg,
              "mean_a_qplus_model": mean_m_pos, "mean_a_qminus_model": mean_m_neg,
              "bias_model": mean_m_pos - mean_m_neg,
              "analytic_2q_bias": 2.0 * det_cfg.q_bias,
              "stat_err_est": float(err),
              "significance_truth_sigma": float((mean_a_pos - mean_a_neg) / err),
              "significance_model_sigma": float((mean_m_pos - mean_m_neg) / err)}

    # ---------------- common-mode vs independent decomposition ---------------- #
    # same-event muons share s_evt: E[a1' a2'] = sigma_evt^2 (means removed analytically)
    a1 = te["a"][0::2]; a2 = te["a"][1::2]
    q1 = te["q"][0::2]; q2 = te["q"][1::2]
    mu1 = det_cfg.scale + det_cfg.q_bias * q1
    mu2 = det_cfg.scale + det_cfg.q_bias * q2
    e1 = a1 - mu1; e2 = a2 - mu2
    cov_evt = float(np.mean(e1 * e2))
    var_tot = float(np.mean(e1 * e1))
    common = {"sigma_evt2_estimate": cov_evt, "sigma_evt2_config": det_cfg.common_mode_sigma ** 2,
              "var_total_estimate": var_tot,
              "sigma_ind2_estimate": var_tot - cov_evt,
              "fraction_evt_of_mass_width_combination": float(cov_evt / (0.5 * (var_tot - cov_evt) + cov_evt)),
              "note": "mass resolution at fixed mass ~ Var((a1+a2)/2) = sigma_ind^2/2 + sigma_evt^2; "
                      "the mass anchor therefore constrains only this combination, so the "
                      "common-mode/independent split is NOT identifiable from peak widths alone.",
              "model_within_event_cov": 0.0}

    # ---------------- anchor (real-data) comparison of sigma_m ---------------- #
    pair_corr = _pair_tail_corr(det_cfg.tail_frac, det_cfg.tail_scale)
    anchor = json.loads((RES / "anchor_calibration.json").read_text(encoding="utf-8")) \
        if (RES / "anchor_calibration.json").exists() else None
    sig_table = {}
    det_sig = {}
    for name in ("jpsi", "psi2s", "ups1s", "z"):
        truth = AC._truth_cache(name, AC.ANCHORS[name]["n"])
        m_t = truth["m_truth"]
        reco_det = respond_pairs(det_cfg, truth, seed=args.seed + 5)
        det_sig[name] = sigma_table_from_reco(reco_det, m_t, name, pair_corr,
                                              AC.ANCHORS["jpsi"]["eta_bins"] if name == "jpsi" else None)
        reco_mod = model_reco_from_truth(model, truth, device)
        sig_table[name] = sigma_table_from_reco(reco_mod, m_t, name, pair_corr,
                                                AC.ANCHORS["jpsi"]["eta_bins"] if name == "jpsi" else None)
        sig_table[name]["anchor_inclusive"] = AC.ANCHORS[name]["inclusive"]
        sig_table[name]["detector_inclusive"] = det_sig[name]["sigma_inclusive_mev"]
        sig_table[name]["ratio_vs_anchor"] = sig_table[name]["sigma_inclusive_mev"] / AC.ANCHORS[name]["inclusive"]
        sig_table[name]["ratio_model_over_detector"] = (sig_table[name]["sigma_inclusive_mev"] /
                                                        det_sig[name]["sigma_inclusive_mev"])

    # ---------------- end-to-end dimuon mass closure ---------------- #
    m_truth = reco_dimuon_mass({"pt1": te["pt"][0::2], "eta1": te["eta"][0::2], "phi1": te["phi"][0::2],
                                "pt2": te["pt"][1::2], "eta2": te["eta"][1::2], "phi2": te["phi"][1::2]})
    m_det = reco_dimuon_mass({"pt1": te["pt_reco"][0::2], "eta1": te["eta_reco"][0::2], "phi1": te["phi_reco"][0::2],
                              "pt2": te["pt_reco"][1::2], "eta2": te["eta_reco"][1::2], "phi2": te["phi_reco"][1::2]})
    model_full = model.sample(torch.as_tensor(np.stack([te["pt"], te["eta"], te["phi"], te["q"]], axis=1),
                                              dtype=torch.float32).to(device), n=1)[0].cpu().numpy()
    m_mod = reco_dimuon_mass({"pt1": model_full[0::2, 0], "eta1": model_full[0::2, 1], "phi1": model_full[0::2, 2],
                              "pt2": model_full[1::2, 0], "eta2": model_full[1::2, 1], "phi2": model_full[1::2, 2]})
    dm_det = np.clip((m_det - m_truth) / np.maximum(m_truth, 1e-6), -1, 1)
    dm_mod = np.clip((m_mod - m_truth) / np.maximum(m_truth, 1e-6), -1, 1)
    e2e = {"n_events": int(m_truth.size),
           "ks(dm_det,dm_model)": ks_1d(dm_det, dm_mod),
           "w1(dm_det,dm_model)": wasserstein_1d(dm_det, dm_mod),
           "w1_mass": w1_over_width(dm_det, dm_mod),
           "tail_ratio(dm_det,dm_model)": tail_ratio(dm_det, dm_mod, frac=0.05),
           "detector_dm_std": float(np.std(dm_det)), "model_dm_std": float(np.std(dm_mod)),
           "note": "dm/m from synthetic single-muon pairing; no efficiency applied; "
                   "model samples muons independently so the tiny event-level common-mode "
                   "correlation is missing (quantified in common_mode block)."}

    # ---------------- assemble + report ---------------- #
    checks = []
    for nm in names:
        s = pit_global[nm]
        checks.append((f"PIT {nm} uniform (KS<=0.01, chi2/ndf<=2)", s["ks_uniform"] <= 0.01 and s["chi2_ndf"] <= 2.0,
                       {"ks": s["ks_uniform"], "chi2_ndf": s["chi2_ndf"]}))
        for L in LEVELS:
            p = int(L * 100)
            dev = abs(cov[nm][f"{p}"] - L)
            checks.append((f"coverage {nm} {p}% (|dev|<=2%)", dev <= 0.02, {"actual": cov[nm][f"{p}"], "dev": dev}))
        checks.append((f"tail_ratio {nm} in 1.00+-0.15",
                       np.isfinite(twos[nm]["tail_ratio"]) and 0.85 <= twos[nm]["tail_ratio"] <= 1.15,
                       {"tail_ratio": twos[nm]["tail_ratio"]}))
        checks.append((f"KS({nm}) model-vs-truth <=0.03", twos[nm]["ks"] <= 0.03, {"ks": twos[nm]["ks"]}))
    for key, val in corr_diff.items():
        checks.append((f"{key} |model-truth|<=0.02", abs(val) <= 0.02, {"diff": val}))
    failures = [{"check": c, "value": v} for c, ok, v in checks if not ok]
    successes = [{"check": c, "value": v} for c, ok, v in checks if ok]

    out = {
        "run_id": args.run, "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "synthetic_pairs": True,
        "honesty": "truth is the SYNTHETIC detector response, not real paired data; "
                   "anchors are real-data peak widths used only as external targets",
        "n_test": n_test, "device": device,
        "detector_provenance": cfg.get("detector_provenance"),
        "pit": {"global": pit_global, "per_pt": pit_pt, "per_eta": pit_eta,
                "worst_pt_bucket": worst_pt, "worst_eta_bucket": worst_eta,
                "u_correlations": u_corr},
        "coverage": {"overall": cov, "per_pt": cov_pt, "per_eta": cov_eta,
                     "worst_abs_dev": float(cov_worst)},
        "two_sample_vs_synthetic_truth": {"overall": twos, "per_pt": twos_pt},
        "moments": moments, "corr_truth": corr_t.tolist(), "corr_model": corr_m.tolist(),
        "corr_diff": corr_diff, "charge_bias": charge,
        "common_mode": common,
        "sigma_m_vs_anchor": sig_table,
        "end_to_end_dimuon": e2e,
        "failures": failures, "successes": successes,
        "wall_s": time.time() - t0,
    }
    out_dir = DIAG / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "diagnostics.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    # plots
    levels_cov = {nm: [(L, cov[nm][f"{int(L*100)}"]) for L in LEVELS] for nm in names}
    try:
        make_plots(out_dir, u, ipt, iet, te, model_r, corr_t, corr_m,
                   {"global": {k: pit_global[k] for k in names}},
                   sig_table, levels_cov, device)
    except Exception as exc:  # plots must never kill the numbers
        print(f"[warn] plotting failed: {exc}")

    # report: failures first
    lines = [f"# Response-model diagnostics -- run {args.run}", "",
             "SYNTHETIC paired truth (otus_core.detector). No real paired data exists in this project.",
             f"model: {cfg['model']['family']}  n_pairs={cfg['train']['n_pairs']}  "
             f"epochs={cfg['train']['epochs']}  detector: {cfg.get('detector_provenance')}", "",
             "## FAILURES (read this first)"]
    if failures:
        for f in failures:
            lines.append(f"  FAIL  {f['check']}: {json.dumps(f['value'])}")
    else:
        lines.append("  (none against the declared tolerances)")
    lines += ["", "## Successes"]
    for s in successes:
        lines.append(f"  ok    {s['check']}: {json.dumps(s['value'])}")
    lines += ["", "## Key numbers",
              f"  PIT chi2/ndf  a={pit_global['a']['chi2_ndf']:.2f} "
              f"b={pit_global['b']['chi2_ndf']:.2f} c={pit_global['c']['chi2_ndf']:.2f}",
              f"  PIT KS        a={pit_global['a']['ks_uniform']:.4f} "
              f"b={pit_global['b']['ks_uniform']:.4f} c={pit_global['c']['ks_uniform']:.4f}",
              f"  coverage68    a={cov['a']['68']:.4f} b={cov['b']['68']:.4f} c={cov['c']['68']:.4f}",
              f"  coverage95    a={cov['a']['95']:.4f} b={cov['b']['95']:.4f} c={cov['c']['95']:.4f}",
              f"  coverage99    a={cov['a']['99']:.4f} b={cov['b']['99']:.4f} c={cov['c']['99']:.4f}",
              f"  tail_ratio    a={twos['a']['tail_ratio']:.3f} b={twos['b']['tail_ratio']:.3f} "
              f"c={twos['c']['tail_ratio']:.3f}",
              f"  KS m-vs-truth a={twos['a']['ks']:.4f} b={twos['b']['ks']:.4f} c={twos['c']['ks']:.4f}",
              f"  corr(a,b) truth={corr_t[0,1]:+.4f} model={corr_m[0,1]:+.4f}  "
              f"corr(a,c) truth={corr_t[0,2]:+.4f} model={corr_m[0,2]:+.4f}  "
              f"corr(b,c) truth={corr_t[1,2]:+.4f} model={corr_m[1,2]:+.4f}",
              f"  worst PIT bucket (pt): {json.dumps(worst_pt)}",
              f"  worst coverage deviation: {cov_worst:.4f}",
              f"  charge bias 2q_bias: truth={charge['bias_truth']:+.2e} "
              f"model={charge['bias_model']:+.2e} analytic={charge['analytic_2q_bias']:+.2e} "
              f"(stat err {charge['stat_err_est']:.2e})",
              f"  common-mode sigma_evt^2={cov_evt:.3e} (config {det_cfg.common_mode_sigma**2:.3e}); "
              f"fraction of mass-width combination = {common['fraction_evt_of_mass_width_combination']:.4f}",
              f"  sigma_m: " + ", ".join(f"{k} {sig_table[k]['sigma_inclusive_mev']:.1f}/"
                                        f"{AC.ANCHORS[k]['inclusive']:.1f} MeV" for k in sig_table),
              f"  end-to-end dm/m: ks={e2e['ks(dm_det,dm_model)']:.4f} "
              f"tail_ratio={e2e['tail_ratio(dm_det,dm_model)']:.3f} w1={e2e['w1(dm_det,dm_model)']:.2e}",
              f"  wall={time.time()-t0:.1f}s"]
    (out_dir / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
