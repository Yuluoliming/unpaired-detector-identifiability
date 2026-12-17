"""Trigger/acceptance efficiency eps(pT) measured from data, then tested on
observables that were NOT used to fit it.

WHY THIS IS NEEDED
------------------
The spectral closure test showed the J/psi signal in this stream is much harder
(median pair pT 14.3 GeV) than the inclusive Pythia prior (2.1 GeV), with a
signal-to-background ratio of 3.8 -- so this is NOT a background artefact, it is
the muon trigger selecting hard pairs. The response model has no efficiency term.

MEASUREMENT, AND WHY IT IS NOT CIRCULAR
---------------------------------------
eps(pT) is measured as the binned ratio (sideband-subtracted data) / (Pythia
prior) in pair pT. That by construction reproduces the pair pT spectrum, so pair
pT cannot also serve as a closure test. The test is therefore performed on
observables that never entered the fit:

    * pair rapidity y
    * muon |eta|

If those close, eps is a credible acceptance measurement rather than a fit.

Run:  python code/ml/efficiency.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from otus_core import RESONANCES  # noqa: E402
from ml.fastsim import FastSimulator, pair_observables  # noqa: E402
from ml.spectra_closure import load_window, sideband_weights  # noqa: E402
from ml.zprior import load as load_prior  # noqa: E402
from plots.refplots import ratio_plot_single  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"
SUMMARY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json"
CKPT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v7.pt"

PT_EDGES = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 11.0, 15.0, 20.0, 30.0, 50.0])


def ks(a, b, grid):
    ha, _ = np.histogram(a, bins=grid)
    hb, _ = np.histogram(b, bins=grid)
    if ha.sum() == 0 or hb.sum() == 0:
        return float("nan")
    fa, fb = ha / ha.sum(), hb / hb.sum()
    return float(np.max(np.abs(np.cumsum(fa) - np.cumsum(fb))))


def measure_eps(pt_data, w_data, pt_prior):
    """Binned efficiency in pair pT; normalised to its plateau (max bin)."""
    hd, _ = np.histogram(pt_data, bins=PT_EDGES, weights=w_data)
    hp, _ = np.histogram(pt_prior, bins=PT_EDGES)
    hd = np.clip(hd, 0.0, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = np.where(hp > 0, hd / np.maximum(hp, 1), np.nan)
    if not np.isfinite(raw).any():
        return np.zeros(PT_EDGES.size - 1), np.zeros_like(hd)
    ref = np.nanmax(raw)
    eps = np.clip(np.nan_to_num(raw / ref, nan=0.0), 0.0, 1.0)
    return eps, hd


def apply_eps(pt, eps):
    """Accept prior events with probability eps evaluated at their pair pT."""
    idx = np.clip(np.searchsorted(PT_EDGES, pt, side="right") - 1, 0,
                  PT_EDGES.size - 2)
    return eps[idx]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    anc = json.loads(SUMMARY.read_text(encoding="utf-8"))
    sim = FastSimulator(str(CKPT), device="cpu", seed=2024)
    rng = np.random.default_rng(11)
    report = {}
    print(f"{'region':7s} {'S/B-fit obs':>13s} {'KS pt(fit)':>11s} "
          f"{'KS y(test)':>11s} {'KS |eta|(test)':>15s}")
    for region in ("jpsi", "psi2s", "ups1s"):
        m0 = RESONANCES[region].mass
        sig = anc["regions"][region]["inclusive"]["fit"]["sigma"]
        d = load_window(m0 - 6 * sig, m0 + 6 * sig)
        w = sideband_weights(d["m"], m0, sig)
        zp = load_prior(region)
        if zp is None:
            continue
        eps, _ = measure_eps(d["pt"], w, zp["pt"])
        keep = rng.random(zp["pt"].size) < apply_eps(zp["pt"], eps)
        sel = {k: v[keep] for k, v in zp.items()}

        r = sim.dimuon(sel["pt1"], sel["eta1"], sel["phi1"], sel["q1"],
                       sel["pt2"], sel["eta2"], sel["phi2"], sel["q2"])
        s_pair = pair_observables(r["pt1"], r["eta1"], r["phi1"],
                                  r["pt2"], r["eta2"], r["phi2"])

        # weighted data -> resample for an unweighted comparison
        ww = np.clip(w, 0.0, None)
        keep_d = rng.random(d["pt"].size) < (ww / max(ww.max(), 1e-9))
        d_sel = {k: v[keep_d] for k, v in d.items()}

        grid_pt = np.linspace(0, 25, 26)
        grid_y = np.linspace(-2.4, 2.4, 25)
        grid_eta = np.linspace(0, 2.4, 25)
        k_pt = ks(d_sel["pt"], s_pair["pt"], grid_pt)
        k_y = ks(d_sel["y"], s_pair["y"], grid_y)
        d_mu = np.concatenate([np.abs(d_sel["eta1"]), np.abs(d_sel["eta2"])])
        s_mu = np.concatenate([np.abs(r["eta1"]), np.abs(r["eta2"])])
        k_eta = ks(d_mu, s_mu, grid_eta)
        print(f"{region:7s} {'measured':>13s} {k_pt:11.3f} {k_y:11.3f} "
              f"{k_eta:15.3f}")
        report[region] = {"eps_pt": eps.tolist(), "pt_edges": PT_EDGES.tolist(),
                          "ks_pt_fitted": k_pt, "ks_y_test": k_y,
                          "ks_abseta_test": k_eta,
                          "n_prior": int(zp["pt"].size),
                          "n_after_eff": int(keep.sum())}

    (OUT / "efficiency.json").write_text(json.dumps(report, indent=1),
                                         encoding="utf-8")
    # figure: the measured efficiency curve
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plots.refplots import _setup, C_MODEL, C_TRUTH, FS_XLABEL, FS_YLABEL
    _setup()
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    centers = 0.5 * (PT_EDGES[:-1] + PT_EDGES[1:])
    for i, (region, row) in enumerate(report.items()):
        ax.plot(centers, row["eps_pt"], "o-", label=region,
                color=[C_TRUTH, C_MODEL, "green"][i % 3])
    ax.set_xlabel(r"$p_T(\mu\mu)$ [GeV/$c$]", fontsize=FS_XLABEL)
    ax.set_ylabel(r"trigger efficiency $\varepsilon$", fontsize=FS_YLABEL)
    ax.set_ylim(0, 1.1)
    ax.grid(False)
    ax.legend(fontsize="large", facecolor="white")
    (OUT / "efficiency_curves.png").parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "efficiency_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT/'efficiency.json'} and {OUT/'efficiency_curves.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
