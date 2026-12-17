"""Delivered mass-response figure for J/psi, psi(2S) and Upsilon(1S).

This module extends fig_mass_response.py.  Differences:

* the checkpoint is the delivered neural_response_v26_meanlim.pt
  (the old script loaded neural_response_v10_fixedboost.pt);
* the truth proxy for the three narrow resonances is built with
  rebuild_at_mass_4vec, the same corrected inverse boost used by
  code/ml/validate_hist.py for the delivered closure; the old script used
  the lab pseudorapidity difference, which is not the pair rest-frame angle;
* the Z panel is dropped: its generator-level truth makes the simulated peak
  wider than the data, which is a truth-prior effect, not a response test.

The background fit, yield scaling and 50-bin histogram are unchanged from the
old figure so the two versions are directly comparable.

Run:  python code/plots/fig_mass_response_v26.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from otus_core import rebuild_at_mass_4vec  # noqa: E402
from otus_core import RESONANCES, kin_from_muons  # noqa: E402
from ml.fastsim import FastSimulator  # noqa: E402
from plots.paper_plots import (ANCHOR_FIT_WINDOW, fit_data_background,  # noqa: E402
                               load_kinematics, observables)
from plots.style import C  # noqa: E402

def _relpath(path):
    """Repo-relative POSIX path, or absolute path when outside the repo root."""
    path = Path(path)
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()

CKPT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v26_meanlim.pt"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "figures" / "paper"
JSON_OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fig_mass_response_v26.json"
C_DATA, C_SIM = "black", "#00BFFF"
REGIONS = ("jpsi", "psi2s", "ups1s")
LABEL = {"jpsi": r"$J/\psi$   trained",
         "psi2s": r"$\psi(2S)$   HELD OUT",
         "ups1s": r"$\Upsilon(1S)$   HELD OUT"}
N_MAX = 200_000
N_BINS = 50
SEED = 3000
SIM_SEED = 2024


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def one_panel(ax, axr, sim, region):
    m0 = RESONANCES[region].mass
    lo, hi = ANCHOR_FIT_WINDOW[region]
    kin = load_kinematics(lo, hi, cap=600_000)
    n = kin["pt1"].size
    rng = np.random.default_rng(SEED)
    take = (rng.choice(n, size=N_MAX, replace=False) if n > N_MAX
            else np.arange(n))
    obs = observables(kin, take)

    mu1, mu2 = rebuild_at_mass_4vec(
        kin["pt1"][take], kin["eta1"][take], kin["phi1"][take],
        kin["pt2"][take], kin["eta2"][take], kin["phi2"][take], m0)
    k1, k2 = kin_from_muons(mu1), kin_from_muons(mu2)
    r = sim.dimuon(k1["pt"], k1["eta"], k1["phi"], kin["q1"][take],
                   k2["pt"], k2["eta"], k2["phi"], kin["q2"][take])

    edges = np.linspace(lo, hi, N_BINS + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    hd, _ = np.histogram(obs["m"], bins=edges)
    hd = hd.astype(float)
    fb = fit_data_background(hd, centers, lo, hi)
    if fb is None:
        raise RuntimeError(f"background fit failed for {region}")
    bkg, _popt = fb
    hp, _ = np.histogram(r["m"], bins=edges)
    hp = hp.astype(float)
    sig_data = float((hd - np.asarray(bkg, dtype=float)).sum())
    scale = max(sig_data, 1.0) / max(float(hp.sum()), 1.0)
    total = hp * scale + np.asarray(bkg, dtype=float)

    ax.stairs(hd, edges, color=C_DATA, lw=1.9, label="Data")
    ax.stairs(total, edges, color=C_SIM, lw=1.9, ls="--",
              label="Simulator + fitted bkg")
    ax.axvline(m0, ls=":", lw=1.0, color="grey")
    ax.set_title(LABEL[region], fontsize=10)
    ax.grid(False)
    ax.set_ylabel("" if ax.get_subplotspec().colspan.start else "counts / bin",
                  fontsize=10)

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(hd > 0, total / np.maximum(hd, 1e-12), np.nan)
        err = ratio * np.sqrt(1.0 / np.maximum(total, 1.0)
                              + 1.0 / np.maximum(hd, 1.0))
    axr.axhline(1.0, ls="--", lw=1.0, color="grey")
    axr.errorbar(centers, ratio, yerr=err, fmt="o", ms=3.0, lw=1.0,
                 color=C_SIM, capsize=0)
    axr.set_ylim(0.4, 1.6)
    axr.set_yticks([0.6, 0.8, 1.0, 1.2, 1.4])
    axr.grid(False)
    good = np.isfinite(ratio) & np.isfinite(err) & (err > 0)
    med = float(np.nanmedian(ratio[np.isfinite(ratio)]))
    chi2 = float(np.sum(((ratio[good] - 1.0) / err[good]) ** 2))
    ndf = int(good.sum())
    cd = np.cumsum(hd) / max(hd.sum(), 1.0)
    ct = np.cumsum(total) / max(total.sum(), 1.0)
    ks = float(np.max(np.abs(cd - ct)))
    axr.text(0.03, 0.06,
             f"median {med:.3f}   $\chi^2$/ndf {chi2 / max(ndf, 1):.1f}",
             transform=axr.transAxes, fontsize=8.0, va="bottom")
    return {"region": region, "median_model_over_data": med, "ks": ks,
            "chi2": chi2, "ndf": ndf, "chi2_ndf": chi2 / max(ndf, 1),
            "n_bins": int(N_BINS), "n_data": int(hd.sum()),
            "n_sim": int(hp.sum()), "n_ratio_points": ndf}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        old = OUT / f"mass_response_three_regions.{ext}"
        keep = OUT / f"mass_response_three_regions.v1.{ext}"
        if old.exists() and not keep.exists():
            shutil.copy2(old, keep)
    sim = FastSimulator(str(CKPT), device="cpu", seed=SIM_SEED)
    fig = plt.figure(figsize=(11.0, 5.0))
    gs = GridSpec(2, len(REGIONS), figure=fig, height_ratios=[2.7, 1.0],
                  hspace=0.08, wspace=0.30)
    report = {"schema_version": 1,
              "generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/fig_mass_response_v26.py",
              "checkpoint": _relpath(CKPT),
              "checkpoint_sha256": sha256(CKPT),
              "truth_construction": "rebuild_at_mass_4vec",
              "n_max": N_MAX, "n_bins": N_BINS, "regions": {}}
    for i, reg in enumerate(REGIONS):
        ax = fig.add_subplot(gs[0, i])
        axr = fig.add_subplot(gs[1, i], sharex=ax)
        st = one_panel(ax, axr, sim, reg)
        report["regions"][reg] = st
        ax.tick_params(labelbottom=False)
        axr.set_xlabel(r"$M_{\mu\mu}$ [GeV/$c^2$]", fontsize=11)
        if i == 0:
            axr.set_ylabel("sim+bkg / data", fontsize=10)
            ax.legend(fontsize=7.5, loc="upper left", framealpha=0.9)
    out = OUT / "mass_response_three_regions.png"
    fig.savefig(out, dpi=400, bbox_inches="tight")
    fig.savefig(OUT / "mass_response_three_regions.pdf", bbox_inches="tight")
    plt.close(fig)
    JSON_OUT.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    print(f"wrote {JSON_OUT}")
    for reg, st in report["regions"].items():
        print(f"  {reg:6s} median {st['median_model_over_data']:.4f}  "
              f"chi2/ndf {st['chi2_ndf']:.2f}  KS {st['ks']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
