# -*- coding: utf-8 -*-
"""Probe (sandbox numbers, not to be quoted): a picture of the J/psi truth sample against the CMS data.

Data: signal of dimuon_pairs_v1 (window minus sidebands with the straight line), RECONSTRUCTED muons.
Truth sample: studies/JPG1M-r, GENERATOR-LEVEL muons after radiation, mass in the window; no detector response.
Four curves per panel, each normalised to unit area over the plotted range:
  data signal; truth sample one row one count; truth sample with its generator weights (PYTHIA's physical
  spectrum); truth sample reweighted to the data in (softer muon pT, harder muon pT, |y|).
Nothing is predicted here: this only draws distributions that the probes of 2026-11-27 already compared.

usage: python -B truth_vs_data_plot.py
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import weight_probe2 as P2  # noqa: E402

INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
PANELS = [
    ("pt", "J/$\\psi$ pair $p_T$ [GeV]", np.array([10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 33, 36, 40, 45, 50, 60, 80.0]), True),
    ("mu_lo", "softer muon $p_T$ [GeV]", np.array([3.5, 4, 5, 6, 7, 7.5, 8, 8.5, 9, 9.5, 10, 11, 12, 13, 14, 16, 18, 20, 25, 30.0]), False),
    ("mu_hi", "harder muon $p_T$ [GeV]", np.array([3.5, 6, 8, 10, 11, 12, 12.5, 13, 13.5, 14, 15, 16, 17, 18, 20, 22, 25, 30, 40.0]), False),
    ("absy", "pair $|y|$", np.linspace(0, 2.4, 13), False),
    ("cos", "decay angle $\\cos\\theta^*$", np.linspace(-1, 1, 21), False),
]


def density(x, w, edges):
    c = np.histogram(x, bins=edges, weights=w)[0]
    e = np.sqrt(np.histogram(x, bins=edges, weights=w ** 2)[0])
    tot, width = c.sum(), np.diff(edges)
    return c / tot / width, e / tot / width


def q(v, d=4):
    return float("{:.{}g}".format(float(v), d))


def main():
    D, S = P2.load_data(), P2.load_sample()
    scheme = P2.SCHEMES["S3_mulo_muhi_absy"]
    idx_d, nb = P2.index_nd(D, scheme)
    idx_s, _ = P2.index_nd(S, scheme)
    tgt = np.clip(np.bincount(idx_d, weights=D["w"], minlength=nb), 0, None)
    rows = np.bincount(idx_s, minlength=nb).astype(np.float64)
    w_rw = np.divide(tgt, rows, out=np.zeros(nb), where=rows > 0)[idx_s]
    one = np.ones(S["pt"].size)
    series = [("truth sample, one row one count", one, BLUE, "-"),
              ("truth sample, generator weights (PYTHIA spectrum)", S["g"], ORANGE, "--"),
              ("truth sample reweighted to data in ($p_T^{soft}$, $p_T^{hard}$, $|y|$)", w_rw, AQUA, "-.")]

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.6), facecolor=SURFACE)
    for ax, (key, label, edges, logy) in zip(axes.flat, PANELS):
        ax.set_facecolor(SURFACE)
        mid = 0.5 * (edges[1:] + edges[:-1])
        for name, w, col, ls in series:
            y, _ = density(S[key], w, edges)
            ax.stairs(y, edges, color=col, linestyle=ls, linewidth=2, label=name)
        y, e = density(D[key], D["w"], edges)
        ax.errorbar(mid, y, yerr=e, fmt="o", color=INK, markersize=4.5, linewidth=1, label="CMS 2012 data, signal (reconstructed)")
        ax.set_xlabel(label)
        ax.set_ylabel("share per unit of the horizontal axis")
        ax.grid(True, color="#e4e3df", linewidth=0.6)
        ax.set_axisbelow(True)
        if logy:
            ax.set_yscale("log")
        else:
            ax.set_ylim(bottom=0)
    ax = axes.flat[5]
    ax.axis("off")
    h, l = axes.flat[0].get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], loc="upper left", frameon=False, fontsize=10, labelcolor=INK)
    ax.text(0.02, 0.38, "Truth sample: PYTHIA 8, 8 TeV, generator-level muons\nafter radiation, no detector response.\n"
            "Data: window minus sidebands.\nEach curve has unit area over the plotted range.\n\n"
            "Probe of 2026-11-27. Sandbox numbers, not to be quoted.", transform=ax.transAxes, fontsize=9.5, color=MUTED, va="top")
    fig.suptitle("J/$\\psi$: the truth sample against the data, before and after reweighting", x=0.01, ha="left", color=INK, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(HERE, "truth_vs_data.png"), dpi=130, facecolor=SURFACE)

    def summ(d, w):
        tot = w.sum()
        return {"mean_pair_pt_GeV": q(np.sum(w * d["pt"]) / tot), "share_pair_pt_below_22": q(w[d["pt"] < 22].sum() / tot),
                "share_softer_muon_below_8": q(w[d["mu_lo"] < 8].sum() / tot), "share_harder_muon_below_13": q(w[d["mu_hi"] < 13].sum() / tot),
                "mean_abs_y": q(np.sum(w * d["absy"]) / tot), "effective_rows": q(tot ** 2 / np.sum(w ** 2), 6)}
    res = {"data_signal": dict(summ(D, D["w"]), signal_pairs=q(D["w"].sum(), 8)), "truth_rows": dict(summ(S, one), rows=int(one.size)),
           "truth_generator_weights": summ(S, S["g"]), "truth_reweighted_S3": dict(summ(S, w_rw), share_of_data_in_bins_without_rows=q(tgt[rows == 0].sum() / tgt.sum(), 3))}
    with open(os.path.join(HERE, "truth_vs_data.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    for k, v in res.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
