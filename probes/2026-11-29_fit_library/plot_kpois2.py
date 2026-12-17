# -*- coding: utf-8 -*-
"""Figure: the four stages of the calibration, widths and the combined metric."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FIG = os.path.join(ROOT, "figures", "2026-11-29_fit_library")
sys.stdout.reconfigure(encoding="utf-8")


def load(name, key):
    d = json.load(open(os.path.join(HERE, name), encoding="utf-8"))
    return np.array(d[key], float)


def main():
    names = json.load(open(os.path.join(HERE, "ksbc2_flat.json"), encoding="utf-8"))["names"]
    stages = [
        ("frozen protocol, 200", np.array(json.load(open(os.path.join(HERE, "kinject.json"), encoding="utf-8"))["zero"]["pull_width"], float), "#1f4fd8"),
        ("aligned toy, 40", load("kpois_gauss_on.json", "width"), "#f2892f"),
        ("+ theta rows dropped, 200", load("ksbc2_flat.json", "width"), "#2f9e57"),
        ("+ tail rows dropped, 200", load("ksbc2_flat_tail.json", "width"), "#c0392b"),
    ]
    fz = json.load(open(os.path.join(HERE, "kinject.json"), encoding="utf-8"))
    kpo = json.load(open(os.path.join(HERE, "kpois_gauss_on.json"), encoding="utf-8"))
    fl = json.load(open(os.path.join(HERE, "ksbc2_flat.json"), encoding="utf-8"))
    ft = json.load(open(os.path.join(HERE, "ksbc2_flat_tail.json"), encoding="utf-8"))
    Pk = np.array(kpo["pulls"], float)
    Rk = np.corrcoef(Pk, rowvar=False)
    pk = Pk.mean(axis=0)
    e_kpois = float(Pk.shape[0] * pk @ np.linalg.inv(Rk) @ pk)
    e = [fz["zero"]["e"], e_kpois, fl["e"], ft["e"]]
    fig, ax = plt.subplots(1, 2, figsize=(17.5, 6.8), gridspec_kw={"width_ratios": [2.0, 1.0]})
    x = np.arange(len(names))
    w = 0.2
    for i, (lab, vals, col) in enumerate(stages):
        ax[0].bar(x + (i - 1.5) * w, vals, w, label=lab, color=col, edgecolor="white", linewidth=0.6)
    ax[0].axhspan(0.9, 1.1, color="0.85", zorder=0)
    ax[0].axhline(1.0, color="0.35", linewidth=0.9, zorder=1)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([n.replace("_", r"$_") + "$" for n in names], fontsize=11)
    ax[0].set_ylabel("width of the pull (quoted error = 1)", fontsize=12)
    ax[0].set_title("(a) each defect accounts for one part of the width\n"
                    "the widths return to 1 only when all three are fixed", fontsize=13)
    ax[0].legend(fontsize=10, loc="upper right", framealpha=0.95)
    ax[0].set_ylim(0, 1.75)
    ax[0].grid(axis="y", color="0.93")
    cols = ["#1f4fd8", "#f2892f", "#2f9e57", "#c0392b"]
    labs = ["frozen\nprotocol", "aligned\ntoy", "+ theta\nrows", "+ tail\nrows"]
    b = ax[1].bar(np.arange(4), e, color=cols, edgecolor="white", linewidth=0.8, width=0.72)
    for i, v in enumerate(e):
        ax[1].text(i, v * 1.06, "%.1f" % v, ha="center", fontsize=12)
    ax[1].axhline(29.8, color="#c0392b", linestyle="--", linewidth=1.2)
    ax[1].text(1.55, 26.0, "frozen line 29.8 = q99.7 of chi2_12", color="#c0392b", fontsize=10.5)
    ax[1].set_yscale("log")
    ax[1].set_ylim(8, 300)
    ax[1].set_xticks(np.arange(4))
    ax[1].set_xticklabels(labs, fontsize=11)
    ax[1].set_ylabel("e = N pbar$^T$ R$^{-1}$ pbar", fontsize=12)
    ax[1].set_title("(b) the combined check follows the widths\n"
                    "and the null of e is a chi2_12 once the protocol is right", fontsize=13)
    ax[1].grid(axis="y", color="0.93")
    fig.suptitle("The data-stage injection test: three defects, three fixes, and the metric returns to its line",
                 fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(FIG, "injection_protocol_v2.png")
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()