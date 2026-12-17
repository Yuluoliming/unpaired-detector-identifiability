"""The Z panel, done honestly.

Why the Z needs a different comparison
    Measured S/B in the Z window is 0.03 at +-1 sigma and 0.13 at +-6 sigma
    (results/ml/z_sb.json): the window is background-dominated because the
    DoubleMu stream carries no isolation. A "simulator + fitted background"
    curve for the Z therefore measures the fit, not the response.

    What is still legitimate is a SHAPE comparison after a parameter-free
    sideband subtraction: it is unbiased, at the cost of large error bars. This
    module produces that panel and puts the S/B on the figure so the reader sees
    the limitation instead of having to find it in the text.

Run:  python code/plots/fig_z_panel.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from otus_core import RESONANCES  # noqa: E402
from ml.encoder_pair import dimuon_mass  # noqa: E402
from ml.fastsim import FastSimulator  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402
from ml.zprior import load as load_prior  # noqa: E402
from plots.style import C, apply_style  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "figures" / "paper"
CKPT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v7.pt"


def main() -> int:
    apply_style()
    m0 = RESONANCES["z"].mass
    sig = json.loads((ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json")
                     .read_text(encoding="utf-8"))["regions"]["z"]["inclusive"]["fit"]["sigma"]
    lo, hi = 86.0, 96.0
    n_sig = 2.0 * sig
    bands = [(m0 - n_sig, m0 + n_sig),
             (m0 - 3.5 * sig, m0 - n_sig),
             (m0 + n_sig, m0 + 3.5 * sig)]

    d = load_window(lo, hi, cap=4_000_000)
    edges = np.linspace(lo, hi, 41)
    c = 0.5 * (edges[:-1] + edges[1:])
    hd, _ = np.histogram(d["m"], bins=edges)
    hd = hd.astype(float)

    # parameter-free sideband weights: +1 in the signal band, -1/2 per sideband
    w = np.zeros_like(hd)
    in_sig = (c >= bands[0][0]) & (c <= bands[0][1])
    sb1 = (c >= bands[1][0]) & (c < bands[1][1])
    sb2 = (c > bands[2][0]) & (c <= bands[2][1])
    w[in_sig] = 1.0
    w[sb1] = -0.5
    w[sb2] = -0.5
    keep = in_sig | sb1 | sb2
    yd = (hd * w)[keep]
    xd = c[keep]
    # Poisson error on the weighted combination
    err = np.sqrt((hd * w * w)[keep])
    n_data = float(hd[keep].sum())
    n_wgt = float((hd * w)[keep].sum())
    sb_ratio = max(n_wgt, 1.0) / max(n_data - n_wgt, 1.0)

    # simulator: generator prior -> response
    zp = load_prior("z")
    sim = FastSimulator(str(CKPT), device="cpu", seed=2024)
    r = sim.dimuon(zp["pt1"], zp["eta1"], zp["phi1"], zp["q1"],
                   zp["pt2"], zp["eta2"], zp["phi2"], zp["q2"])
    ms = dimuon_mass(r["pt1"], r["eta1"], r["phi1"], r["pt2"], r["eta2"], r["phi2"])
    hs, _ = np.histogram(ms, bins=edges)
    hs = hs.astype(float)[keep]
    hs = hs / max(hs.sum(), 1.0) * max(n_wgt, 1.0)   # match the subtracted yield

    fig = plt.figure(figsize=(6.6, 5.0))
    gs = GridSpec(2, 1, figure=fig, height_ratios=[2.6, 1.0], hspace=0.06)
    ax = fig.add_subplot(gs[0])
    axr = fig.add_subplot(gs[1], sharex=ax)

    ax.errorbar(xd, yd, yerr=err, fmt="o", ms=3.2, lw=1.0, color="black",
                capsize=0, label="Data (sideband-subtracted)")
    ax.stairs(hs, np.array([*xd, xd[-1]], dtype=float), color=C["model"],
              lw=1.9, ls="--", label="Simulator (MG5+Pythia prior $\\to$ response)")
    ax.axhline(0.0, lw=0.9, color=C["bg"])
    ax.set_ylabel("sideband-subtracted counts / bin", fontsize=11)
    ax.grid(False)
    ax.legend(fontsize=8, loc="upper right", framealpha=0.92)
    ax.text(0.02, 0.94, f"$S/B \\simeq {sb_ratio:.2f}$ — background-dominated;\n"
                        "sideband subtraction only, no parameterised background",
            transform=ax.transAxes, va="top", fontsize=8, style="italic",
            color=C["muted"])

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(yd > 0, hs / np.maximum(yd, 1e-12), np.nan)
        rerr = ratio * np.sqrt((err / np.maximum(np.abs(yd), 1e-12)) ** 2
                               + 1.0 / np.maximum(hs, 1.0))
    axr.axhline(1.0, ls="--", lw=1.0, color="grey")
    axr.errorbar(xd, ratio, yerr=rerr, fmt="o", ms=3.0, lw=1.0,
                 color=C["model"], capsize=0)
    axr.set_ylim(0.0, 2.4)
    axr.set_yticks([0.5, 1.0, 1.5, 2.0])
    axr.set_ylabel("sim / data", fontsize=11)
    axr.set_xlabel(r"$M_{\mu\mu}$ [GeV/$c^2$]", fontsize=13)
    axr.grid(False)
    ok = np.isfinite(ratio)
    med = float(np.nanmedian(ratio[ok])) if ok.any() else float("nan")
    axr.text(0.03, 0.08, f"median {med:.2f}", transform=axr.transAxes,
             fontsize=9, va="bottom")

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "z_mass_response_sideband.png", dpi=400, bbox_inches="tight")
    fig.savefig(OUT / "z_mass_response_sideband.pdf", bbox_inches="tight")
    plt.close(fig)
    info = {"m0": m0, "sigma_MeV": sig * 1000, "window": [lo, hi],
            "sidebands": bands[1:], "S_over_B": sb_ratio,
            "n_in_window": n_data, "median_ratio": med,
            "note": "parameter-free sideband subtraction; the window is "
                    "background dominated, see results/ml/z_sb.json"}
    (OUT / "z_panel.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"wrote {OUT/'z_mass_response_sideband.png'}  S/B={sb_ratio:.3f}  median={med:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
