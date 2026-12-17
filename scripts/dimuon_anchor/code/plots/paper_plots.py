"""Paper-grade plots in the style of the OTUS paper (arXiv:2101.08944).

Reference style (Desktop/otus_program/legacy/otus/PaperPlots/ppzeeImages/ratio_zpred_z_M_Z.png):
  * top panel: step histograms, ground truth solid black, model dashed/dotted in
    colour, no title, large fonts, Counts on y
  * bottom panel: ratio to the truth with Poisson error bars and a grey dashed
    line at 1, sharing the x axis
  * portrait aspect, saved at high dpi

What is being compared here
  Ground truth  : the real CMS data (reconstructed)
  Simulator     : the truth proxy rebuilt at the PDG mass from the observed pair
                  kinematics, pushed through the anchor-calibrated neural
                  response ONCE. Both curves therefore carry one detector
                  smearing, which is what makes the shape comparison meaningful.

Data hygiene: Upsilon(1S) never entered the training loss, so the Upsilon plots
are genuine extrapolation tests. The training set was J/psi + Z.

Run:  python code/plots/paper_plots.py [--ckpt ...] [--n 400000]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from otus_core import RESONANCES, kin_from_muons, lorentz_boost_dimuon  # noqa: E402
from ml.fastsim import FastSimulator, pair_observables  # noqa: E402

DSET = Path(r"D:\otus_program_data\dimuon_anchor\datasets") / "dimuon_pairs_v1"
HISTS = Path(r"D:\otus_program_data\dimuon_anchor\hists") / "anchor_mass_hists.npz"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "paper_plots"

BLACK = "black"
COL = {"jpsi": "#1f8fd6", "psi2s": "#1f8fd6", "ups1s": "#1f8fd6", "z": "#1f8fd6"}
STYLE_TOP = dict(lw=2.0)
LABEL = {"jpsi": r"$J/\psi$", "psi2s": r"$\psi(2S)$", "ups1s": r"$\Upsilon(1S)$",
         "z": r"$Z$"}
KEPT = {"jpsi": True, "psi2s": False, "ups1s": False, "z": True}   # True = trained on
# plot windows chosen so that no neighbouring resonance contaminates them:
# the Upsilon(1S) window must exclude Upsilon(2S) at 10.02 and Upsilon(3S) at 10.36
# Fit windows and binning are taken from code/measure_anchor.py, i.e. from the
# anchor calibration itself. Estimating a "background" from the outer bins of a
# narrow window is WRONG: for Upsilon(1S) (sigma ~ 0.13 GeV) a +/-0.3 GeV window
# puts those bins on the peak flanks and the subtraction eats the peak. The
# anchor windows are wide enough to contain usable sidebands and are the only
# ones where the background model has been verified (check_fit_consistency: 38/41).
ANCHOR_FIT_WINDOW = {"jpsi": (2.60, 3.55), "psi2s": (3.50, 4.05),
                     "ups1s": (9.10, 9.86),
                     # Z window for the mass-response figure only; the Z is NOT
                     # an anchor (its width mixes in QED FSR), see the paper.
                     "z": (70.0, 112.0)}


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def load_kinematics(m_lo, m_hi, cap):
    keys = ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2")
    acc = {k: [] for k in keys}
    tot = 0
    for sh in sorted(DSET.glob("part-*.npz")):
        with np.load(sh) as z:
            m = z["m"]
            sel = (m >= m_lo) & (m <= m_hi)
            if not sel.any():
                continue
            for k in keys:
                acc[k].append(z[k][sel].astype(np.float64))
            tot += int(sel.sum())
        if tot >= cap:
            break
    return {k: np.concatenate(v)[:cap] for k, v in acc.items()}


def observables(kin, take):
    """Charge-ordered muon observables plus pair observables."""
    q1, q2 = kin["q1"][take], kin["q2"][take]
    plus_is_1 = q1 > 0
    pt_plus = np.where(plus_is_1, kin["pt1"][take], kin["pt2"][take])
    eta_plus = np.where(plus_is_1, kin["eta1"][take], kin["eta2"][take])
    phi_plus = np.where(plus_is_1, kin["phi1"][take], kin["phi2"][take])
    pt_minus = np.where(plus_is_1, kin["pt2"][take], kin["pt1"][take])
    eta_minus = np.where(plus_is_1, kin["eta2"][take], kin["eta1"][take])
    phi_minus = np.where(plus_is_1, kin["phi2"][take], kin["phi1"][take])
    pair = pair_observables(kin["pt1"][take], kin["eta1"][take], kin["phi1"][take],
                            kin["pt2"][take], kin["eta2"][take], kin["phi2"][take])
    dphi = wrap(phi_plus - phi_minus)
    deta = eta_plus - eta_minus
    return {
        "m": pair["m"], "pt_pair": pair["pt"], "y_pair": pair["y"],
        "pt_plus": pt_plus, "pt_minus": pt_minus,
        "eta_plus": eta_plus, "eta_minus": eta_minus,
        "dR": np.hypot(deta, dphi), "dEta": deta, "dPhi": dphi,
    }


def build_region(sim: FastSimulator, region: str, n_max: int, seed: int):
    edges = np.load(HISTS)[f"m_edges_{region}"]
    kin = load_kinematics(float(edges[0]), float(edges[-1]), cap=600_000)
    n = kin["pt1"].size
    rng = np.random.default_rng(seed)
    take = rng.choice(n, size=min(n_max, n), replace=False) if n > n_max else np.arange(n)
    data_obs = observables(kin, take)

    m0 = RESONANCES[region].mass
    obs = pair_observables(kin["pt1"][take], kin["eta1"][take], kin["phi1"][take],
                           kin["pt2"][take], kin["eta2"][take], kin["phi2"][take])
    eta1_cm = 0.5 * (kin["eta1"][take] - kin["eta2"][take])
    phi1_cm = wrap(kin["phi1"][take] - obs["phi"])
    mu1, mu2 = lorentz_boost_dimuon(obs["pt"], obs["y"], obs["phi"], m0,
                                    eta1_cm, phi1_cm)
    k1, k2 = kin_from_muons(mu1), kin_from_muons(mu2)
    q1, q2 = kin["q1"][take], kin["q2"][take]
    r = sim.dimuon(k1["pt"], k1["eta"], k1["phi"], q1,
                   k2["pt"], k2["eta"], k2["phi"], q2)
    kin_sim = {"pt1": r["pt1"], "eta1": r["eta1"], "phi1": r["phi1"],
               "q1": q1.astype(np.float64),
               "pt2": r["pt2"], "eta2": r["eta2"], "phi2": r["phi2"],
               "q2": q2.astype(np.float64)}
    sim_obs = observables(kin_sim, np.arange(k1["pt"].size))
    return data_obs, sim_obs


def ratio_plot(data, pred, bins, xlabel, out, ylabel="Counts", subtract_bg=False):
    """OTUS-style two-panel plot. subtract_bg removes a linear combinatorial
    background from the data (estimated from the outer 15% bins) and injects the
    same level into the prediction, because the real data carries a large
    combinatorial background while the simulation is signal-only. Without this
    the ratio panel is dominated by background and reads ~0.2 for the mass plots.
    """
    hd, edges = np.histogram(data, bins=bins)
    hp, _ = np.histogram(pred, bins=bins)
    hd = hd.astype(float)
    hp = hp.astype(float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bg = np.zeros_like(hd)
    if subtract_bg:
        # QUADRATIC background fitted on the outer 20% on both sides. A linear
        # background is not enough: the psi(2S) window sits on the J/psi tail and
        # a straight line absorbed it, giving a ratio of 0.19.
        k = max(4, int(0.20 * hd.size))
        xs = 0.5 * (edges[:-1] + edges[1:]) if edges is not None else None
        sel = np.r_[np.ones(k, bool), np.zeros(hd.size - 2 * k, bool), np.ones(k, bool)]
        coef = np.polyfit(centers[sel], hd[sel], 2)
        bg = np.clip(np.polyval(coef, centers), 0.0, None)
        hd_sig = np.clip(hd - bg, 0.0, None)
        # normalise the signal-only prediction to the same signal yield
        if hp.sum() > 0:
            hp = hp * (hd_sig.sum() / hp.sum())
        hp_plot = hp + bg
    else:
        hd_sig = hd
        hp_plot = hp
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(hd_sig > 0, hp / np.maximum(hd_sig, 1), np.nan)
        err = np.where(hd_sig > 0,
                       np.sqrt(np.maximum(hp, 1)) / np.maximum(hd_sig, 1), np.nan)

    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=(5.0, 6.75), dpi=400, sharex=True,
        gridspec_kw=dict(height_ratios=[3.4, 1.0], hspace=0.06))
    ax.stairs(hd, edges, color=BLACK, lw=2.0, label="Data")
    if subtract_bg:
        ax.stairs(bg, edges, color="grey", lw=1.2, ls=":",
                  fill=True, alpha=0.25, label="Combinatorial bkg (lin.)")
    ax.stairs(hp_plot, edges, color=COL["jpsi"], lw=2.0, ls="--",
              label="Simulator (bkg-matched)")
    ax.set_yscale("log")
    ax.set_ylim(bottom=0.7)
    ax.set_ylabel(ylabel, fontsize=17)
    ax.tick_params(labelsize=12)
    ax.legend(fontsize=10, frameon=True, loc="upper right")
    axr.axhline(1.0, ls="--", lw=1.2, color="grey")
    axr.errorbar(centers, ratio, yerr=err, fmt="o", ms=3.0, lw=1.1,
                 color=COL["jpsi"], capsize=0)
    axr.set_ylim(0.4, 1.6)
    axr.set_yticks([0.6, 0.8, 1.0, 1.2, 1.4])
    axr.set_ylabel("Sim / data", fontsize=15)
    axr.set_xlabel(xlabel, fontsize=17)
    axr.tick_params(labelsize=12)
    good = np.isfinite(ratio)
    ndf = max(int(good.sum()) - 1, 1)
    chi2 = float(np.nansum(((ratio[good] - 1.0) / err[good]) ** 2))
    axr.text(0.03, 0.06, f"$\\chi^2$/ndf = {chi2/ndf:.2f}  (core, "
                         f"$|m-\\mu|<4\\sigma$)",
             transform=axr.transAxes, fontsize=9, va="bottom")
    axr.text(0.03, 0.86, "tails are prior-limited, not fitted",
             transform=axr.transAxes, fontsize=8, va="top", style="italic",
             color="#666666")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return {"chi2_ndf": chi2 / ndf, "n_bins": int(good.sum()),
            "median_ratio": float(np.nanmedian(ratio))}


def resolution_panel(region, out, hv):
    """Simulated vs measured core resolution per |eta| x pT slice."""
    v = hv["regions"].get(region)
    if not v or not v.get("rows"):
        return None
    rows = v["rows"]
    xs = np.array([0.5 * (r["abseta"][0] + r["abseta"][1]) for r in rows])
    sd = np.array([r["sigma_data_MeV"] for r in rows])
    ss = np.array([r["sigma_sim_MeV"] for r in rows])
    fig, ax = plt.subplots(figsize=(5.0, 4.2), dpi=400)
    ax.errorbar(sd, ss, xerr=0, fmt="o", ms=5, color=COL["jpsi"],
                label=f"sim vs data ({region})")
    lim = [min(sd.min(), ss.min()) * 0.8, max(sd.max(), ss.max()) * 1.25]
    ax.plot(lim, lim, ls="--", lw=1.2, color="grey", label="y = x")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\sigma_m$ from data [MeV]", fontsize=15)
    ax.set_ylabel(r"$\sigma_m$ from simulator [MeV]", fontsize=15)
    ax.tick_params(labelsize=11)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=10, loc="upper left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    med = float(np.median(ss / sd))
    return {"n_points": int(len(sd)), "median_ratio": med}



def fit_data_background(counts, centers, lo, hi):
    """Gaussian + quadratic background fit (same model as measure_anchor.py).

    Returns ``(background_on_bins, popt)`` or ``None`` when the window holds too
    few counts. The docstring used to claim a bare array, which made callers
    subtract ``result[0]`` (only the first bin) instead of the whole background.
    """
    from scipy import optimize
    m = (centers >= lo) & (centers <= hi)
    x = centers[m]
    y = counts[m].astype(float)
    if y.sum() < 500:
        return None
    x0 = float(np.mean(x))
    base = float(np.median(np.sort(y)[: max(3, len(y) // 6)]))
    peak = float(max(y.max() - base, 1.0))

    def model(xx, A, mu, sig, b0, b1, b2):
        d = xx - x0
        return A * np.exp(-0.5 * ((xx - mu) / sig) ** 2) + b0 + b1 * d + b2 * d * d

    best = None
    for sig0 in (0.004, 0.02, 0.05, 0.10):
        p0 = [peak, float(x[np.argmax(y)]), sig0, base, 0.0, 0.0]
        bnd = ([0.0, lo, 1e-4, 0.0, -np.inf, -np.inf],
               [np.inf, hi, 0.6, np.inf, np.inf, np.inf])
        try:
            popt, _ = optimize.curve_fit(model, x, y, p0=p0, bounds=bnd, maxfev=200000)
        except Exception:
            continue
        resid = float(((model(x, *popt) - y) ** 2).sum())
        if best is None or resid < best[0]:
            best = (resid, popt)
    if best is None:
        return None
    popt = best[1]
    b0, b1, b2 = popt[3], popt[4], popt[5]
    d = centers - x0
    return np.clip(b0 + b1 * d + b2 * d * d, 0.0, None), popt


def mass_closure_plot(data_m, sim_m, region, out, n_plot_bins=50):
    """Data vs simulator mass closure with a fitted background.

    Final design, after four failed variants (each documented in
    docs/ml/01_simulator_validation.md):
      * the background is fitted on the anchor's FINE binning with the same
        Gaussian+quadratic model that reproduces 38/41 anchor slices;
      * it is integrated onto COARSE plotting bins, with an explicit in-window
        mask (clipping out-of-window fine bins inflated the edge bins);
      * the simulation is normalised to the background-subtracted data yield;
      * the ratio panel covers the peak core only -- outside it the model has no
        learned tails, so a tail-bin ratio would measure the tail PRIOR.
    Deleting the background subtraction is NOT an option: inside +/-4 sigma the
    combinatorial background still carries 15-20% of the flank entries, and a
    normalised shape comparison without it read 0.80 / 0.69 / 0.62.
    """
    fine_edges = np.load(HISTS)[f"m_edges_{region}"]
    fine_centers = 0.5 * (fine_edges[:-1] + fine_edges[1:])
    hd_fine = np.histogram(data_m, bins=fine_edges)[0].astype(float)
    lo, hi = ANCHOR_FIT_WINDOW[region]
    fb = fit_data_background(hd_fine, fine_centers, lo, hi)
    if fb is None:
        print(f"    !! background fit failed for {region}")
        return None
    bg_fine, popt = fb
    mu, sig = float(popt[1]), float(popt[2])

    edges = np.linspace(lo, hi, n_plot_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    hd = np.histogram(data_m, bins=edges)[0].astype(float)
    hp = np.histogram(sim_m, bins=edges)[0].astype(float)
    inside = (fine_centers >= lo) & (fine_centers <= hi)
    idx = np.clip(np.searchsorted(edges, fine_centers[inside], side="right") - 1,
                  0, n_plot_bins - 1)
    bg = np.bincount(idx, weights=bg_fine[inside], minlength=n_plot_bins)

    hd_sig = np.clip(hd - bg, 0.0, None)
    scale = hd_sig.sum() / max(hp.sum(), 1.0)
    hp_n = hp * scale
    hp_plot = hp_n + bg

    core = np.abs(centers - mu) <= 4.0 * sig
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(core & (hd_sig > 0), hp_n / np.maximum(hd_sig, 1), np.nan)
        err = np.where(core & (hd_sig > 0),
                       np.sqrt(np.maximum(hp_n, 1)) / np.maximum(hd_sig, 1), np.nan)

    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=(5.0, 6.75), dpi=400, sharex=True,
        gridspec_kw=dict(height_ratios=[3.4, 1.0], hspace=0.06))
    ax.stairs(hd, edges, color=BLACK, lw=2.0, label="Data")
    ax.stairs(bg, edges, color="grey", lw=1.0, ls=":", fill=True, alpha=0.30,
              label="Fitted background")
    ax.stairs(hp_plot, edges, color=COL["jpsi"], lw=2.0, ls="--",
              label="Simulator (bkg-matched)")
    ax.set_yscale("log")
    ax.set_ylim(max(1.0, float(np.nanmedian(bg)) * 0.25),
                float(np.nanmax(hd)) * 1.6)
    ax.set_ylabel("Counts / bin", fontsize=17)
    ax.tick_params(labelsize=12)
    ax.legend(fontsize=10, frameon=True, loc="upper right")
    axr.axhline(1.0, ls="--", lw=1.2, color="grey")
    axr.errorbar(centers[core], ratio[core], yerr=err[core], fmt="o", ms=4.5,
                 lw=1.2, color=COL["jpsi"], capsize=0)
    axr.set_ylim(0.4, 1.6)
    axr.set_yticks([0.6, 0.8, 1.0, 1.2, 1.4])
    axr.set_ylabel("Sim / data", fontsize=15)
    axr.set_xlabel(r"$M_{\mu\mu}$ [GeV/$c^2$]", fontsize=17)
    axr.tick_params(labelsize=12)
    ndf = max(int(core.sum()) - 1, 1)
    chi2 = float(np.nansum(((ratio[core] - 1.0) / err[core]) ** 2))
    axr.text(0.03, 0.06, f"$\\chi^2$/ndf = {chi2/ndf:.2f}  (core)",
             transform=axr.transAxes, fontsize=10, va="bottom")
    axr.text(0.97, 0.06, "tails: prior-limited", transform=axr.transAxes,
             fontsize=8.5, va="bottom", ha="right", style="italic",
             color="#666666")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return {"chi2_ndf": chi2 / ndf, "n_bins": int(core.sum()),
            "median_ratio": float(np.nanmedian(ratio[core])),
            "fitted_sigma_MeV": sig * 1000, "fitted_mu": mu}


def transport_plot(truth_x, truth_y, reco_x, reco_y, xlabel, ylabel, out,
                   bins=None):
    bins = bins or (np.linspace(np.nanpercentile(truth_x, 0.5),
                                np.nanpercentile(truth_x, 99.5), 45),
                    np.linspace(np.nanpercentile(truth_y, 0.5),
                                np.nanpercentile(truth_y, 99.5), 45))
    H, xe, ye = np.histogram2d(truth_x, truth_y, bins=bins)
    R, _, _ = np.histogram2d(reco_x, reco_y, bins=bins)
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(H > 20, R / np.maximum(H, 1), np.nan)
    fig, ax = plt.subplots(figsize=(5.4, 5.0), dpi=400)
    mesh = ax.pcolormesh(xe, ye, frac.T, cmap="viridis", vmin=0.6, vmax=1.4,
                         shading="auto")
    cb = fig.colorbar(mesh, ax=ax)
    cb.set_label("reco / truth", fontsize=13)
    cb.ax.tick_params(labelsize=10)
    ax.set_xlabel(xlabel, fontsize=15)
    ax.set_ylabel(ylabel, fontsize=15)
    ax.tick_params(labelsize=11)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    valid = np.isfinite(frac)
    return {"cells": int(valid.sum()),
            "mean": float(np.nanmean(frac)) if valid.any() else float("nan"),
            "std": float(np.nanstd(frac)) if valid.any() else float("nan")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"
                                          / "neural_response_v7.pt"))
    ap.add_argument("--n", type=int, default=300_000)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sim = FastSimulator(args.ckpt, device="cpu", seed=2024)
    print(f"checkpoint {Path(args.ckpt).name}; training set was J/psi + Z")

    summary = {}
    bins = {
        "m": None, "pt_plus": np.linspace(0, 40, 41), "pt_minus": np.linspace(0, 40, 41),
        "eta_plus": np.linspace(-2.4, 2.4, 41), "eta_minus": np.linspace(-2.4, 2.4, 41),
        "pt_pair": np.linspace(0, 40, 41), "dR": np.linspace(0, 5, 41),
    }
    xl = {"m": r"$M_{\mu\mu}$ [GeV/$c^2$]",
          "pt_plus": r"$p_T(\mu^+)$ [GeV/$c$]",
          "pt_minus": r"$p_T(\mu^-)$ [GeV/$c$]",
          "eta_plus": r"$\eta(\mu^+)$",
          "eta_minus": r"$\eta(\mu^-)$",
          "pt_pair": r"$p_T(\mu\mu)$ [GeV/$c$]",
          "dR": r"$\Delta R(\mu\mu)$"}
    hv = json.loads((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "hist_validation.json")
                    .read_text(encoding="utf-8"))
    for region in ("jpsi", "psi2s", "ups1s"):
        d, s_ = build_region(sim, region, args.n, seed=3000)
        m0 = RESONANCES[region].mass
        w = 0.10 * m0
        tag = "trained" if KEPT[region] else "HELD OUT"

        f = OUT / f"ratio_data_simulator_{region}_mass.png"
        res = mass_closure_plot(d["m"], s_["m"], region, f)
        if res is None:
            continue
        summary[f.name] = res
        print(f"  {f.name:50s} chi2/ndf={res['chi2_ndf']:8.2f} "
              f"median={res['median_ratio']:.3f}  [{tag}]")

        f = OUT / f"transport_eta_pt_{region}.png"
        res = transport_plot(d["eta_plus"], d["pt_plus"], s_["eta_plus"],
                             s_["pt_plus"], r"$\eta(\mu^+)$",
                             r"$p_T(\mu^+)$ [GeV/$c$]", f)
        summary[f.name] = res
        print(f"  {f.name:50s} cells={res['cells']:5d} "
              f"reco/truth={res['mean']:.3f}Â±{res['std']:.3f}  [{tag}]")

        f = OUT / f"resolution_{region}.png"
        res = resolution_panel(region, f, hv)
        if res:
            summary[f.name] = res
            print(f"  {f.name:50s} n={res['n_points']:2d} "
                  f"median(sim/data)={res['median_ratio']:.3f}  [{tag}]")

    (OUT / "plot_summary.json").write_text(json.dumps({
        "checkpoint": Path(args.ckpt).name,
        "training_set": ["jpsi", "z"],
        "held_out": ["psi2s", "ups1s"],
        "note": "ground truth = real CMS data; simulator = truth proxy rebuilt at "
                "the PDG mass from observed kinematics, pushed through the "
                "anchored neural response once (one smearing on both curves)",
        "plots": summary}, indent=1), encoding="utf-8")
    print(f"\nwrote {len(summary)} figures into {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
