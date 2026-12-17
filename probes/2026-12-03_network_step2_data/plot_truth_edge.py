# -*- coding: utf-8 -*-
"""Why the truth J/psi peak has a sharp right edge (a figure; reads the model pool only).

Ziqing 2026-12-04: "为什么Jpsi的真值峰的右边是一个hard cut？" (the green histogram of input_output_spectra.png).
Answer shown here: it is not a cut of ours.  PYTHIA draws the J/psi mass from a Breit-Wigner of width 90 keV and
keeps it inside its particle-table range (id 443: m0 3.09692, mWidth 0.00009, mMin 3.09602, mMax 3.09782 GeV, read
from the xmldoc of the 8.312 copy in WSL); final-state radiation can only lower the mass of the muon pair.  So nothing
lies above 3.0978 GeV, and in 5 MeV bins the whole peak falls into one bin.
Truth mass = mass of the two muons after radiation, from the pool's generated pT, eta, phi (as nd_spectra.py); model
weights w.  The only cut on this mass anywhere is the pool's generator-level band 2.60-3.55 GeV.
usage: python -B plot_truth_edge.py -> ../../figures/2026-12-03_network_step2_data/truth_peak_edge.png, nd_truth_edge.json
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "figures", "2026-12-03_network_step2_data")
POOL = "D:/otus_program_data/probe_cache/phi_network_2026-12-03/j_chain.npz"
M0, MMU = 3.0969, 0.1056583745
PY = {"m0": 3.09692, "width": 0.00009, "mMin": 3.09602, "mMax": 3.09782}
BLUE, ORANGE, GREEN, MUTE = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
SURF, INK, INK2, GRID, BAND = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#e9e8e3"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "savefig.facecolor": SURF, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})


def main():
    z = np.load(POOL)
    g = {k: np.asarray(z[k], dtype=np.float64) for k in ("gpt_p", "gpt_n", "eg_p", "eg_n", "pg_p", "pg_n", "w")}
    e1 = np.sqrt(g["gpt_p"] ** 2 * np.cosh(g["eg_p"]) ** 2 + MMU ** 2)
    e2 = np.sqrt(g["gpt_n"] ** 2 * np.cosh(g["eg_n"]) ** 2 + MMU ** 2)
    m = np.sqrt(np.maximum(2.0 * MMU ** 2 + 2.0 * (e1 * e2 - g["gpt_p"] * g["gpt_n"] * (np.cos(g["pg_p"] - g["pg_n"]) + np.sinh(g["eg_p"]) * np.sinh(g["eg_n"]))), 0.0))
    w = g["w"]
    x = 1e3 * (m - M0)                                                    # MeV relative to 3.0969 GeV
    sw = w.sum()
    frac = lambda s: float(w[s].sum() / sw)
    rec = {"pairs": int(m.size), "largest_mass_GeV": float(m.max()), "largest_mass_minus_pythia_mMax_keV": float(1e6 * (m.max() - PY["mMax"])),
           "weight_above_pythia_mMax": frac(m > PY["mMax"] + 5e-6), "weight_between_mMin_and_mMax": frac((m >= PY["mMin"]) & (m <= PY["mMax"] + 5e-6)),
           "weight_below_mMin": frac(m < PY["mMin"]), "weight_more_than_5_MeV_below_the_pole": frac(x < -5.0),
           "weight_more_than_50_MeV_below_the_pole": frac(x < -50.0), "smallest_mass_GeV": float(m.min()), "pythia_table": PY}
    json.dump(rec, open(os.path.join(HERE, "nd_truth_edge.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(rec, indent=1))

    fig, ax = plt.subplots(1, 2, figsize=(12.4, 4.5), gridspec_kw={"width_ratios": [1.0, 1.25]})
    # (a) the scale of the figure Ziqing saw: 5 MeV bins
    a = ax[0]
    edges = np.arange(2.95, 3.2501, 0.005)
    h = np.histogram(m, bins=edges, weights=w)[0] / sw
    a.stairs(h, 1e3 * (edges - M0), color=GREEN, lw=1.6, baseline=None)
    a.set_yscale("log")
    a.set_ylim(2e-5, 2.0)
    a.set_xlabel("truth mass of the muon pair − 3.0969 GeV   [MeV]")
    a.set_ylabel("share of the pool's weight per 5 MeV bin")
    a.annotate("everything above the pole\nsits in this one bin", (2.5, h[np.searchsorted(edges, M0) - 1]), xytext=(30, -6), textcoords="offset points", fontsize=8, color=INK,
               arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
    a.annotate("radiative tail: the photon\ncarries the missing mass", (-105.0, 1.6e-2), fontsize=8, color=INK, ha="center")
    a.set_title("(a) 5 MeV bins, as in the spectrum figure:\nthe right side looks like a wall", loc="left", fontsize=9.5, color=INK)
    # (b) zoom: 20 keV bins
    b = ax[1]
    edges = np.arange(-4.0, 2.0001, 0.02)
    h = np.histogram(x, bins=edges, weights=w)[0] / sw
    b.stairs(h, edges, color=GREEN, lw=1.2, baseline=None, label="model pool, truth (after radiation)")
    xc = 0.5 * (edges[1:] + edges[:-1])
    d0, gam = 1e3 * (PY["m0"] - M0), 1e3 * PY["width"]
    bw = (gam / 2.0) ** 2 / ((xc - d0) ** 2 + (gam / 2.0) ** 2)
    top = (xc > d0 + 0.1) & (xc < 1e3 * (PY["mMax"] - M0) - 0.05)        # normalise on the high side: no radiation there
    b.plot(xc, bw * h[top].sum() / bw[top].sum(), "--", color=INK2, lw=1.0, label="Breit–Wigner, width 90 keV (scaled to the high side)")
    for v, lab, ha in ((1e3 * (PY["mMin"] - M0), "PYTHIA mMin\n3.09602 GeV", "right"), (1e3 * (PY["mMax"] - M0), "PYTHIA mMax\n3.09782 GeV", "left")):
        b.axvline(v, color=ORANGE, lw=1.1)
        b.annotate(lab, (v, 0.74), xycoords=("data", "axes fraction"), xytext=(-5 if ha == "right" else 5, 0), textcoords="offset points", ha=ha, va="top", fontsize=8, color=INK)
    b.set_yscale("log")
    b.set_ylim(1e-6, 1.0)
    b.set_xlim(-4.0, 2.0)
    b.set_xlabel("truth mass of the muon pair − 3.0969 GeV   [MeV]")
    b.set_ylabel("share of the pool's weight per 20 keV bin")
    b.annotate("largest mass in the pool:\n%.5f GeV; nothing above" % rec["largest_mass_GeV"], (1e3 * (PY["mMax"] - M0), 3e-6), xytext=(8, 0), textcoords="offset points", fontsize=8, color=INK)
    b.annotate("below mMin: pairs that radiated\n(%.0f%% of the weight is more than\n5 MeV below the pole)" % (100 * rec["weight_more_than_5_MeV_below_the_pole"]), (-3.9, 3e-6), fontsize=8, color=INK)
    b.legend(loc="upper left", frameon=False, fontsize=8)
    b.set_title("(b) zoom, 20 keV bins: the natural line shape, cut at the generator's own\nmass range; radiation only lowers the mass", loc="left", fontsize=9.5, color=INK)
    fig.tight_layout(w_pad=2.0)
    p = os.path.join(OUT, "truth_peak_edge.png")
    fig.savefig(p, dpi=170)
    plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    main()
