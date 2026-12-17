# -*- coding: utf-8 -*-
"""Is the fit at its minimum?  The same toy with both step solvers, and what the T=200 pulls looked like
with each."""
import os, sys, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FIG = os.path.join(ROOT, "figures", "2026-11-29_fit_library")
os.makedirs(FIG, exist_ok=True)

conv = json.load(open(os.path.join(HERE, "kconv2.json")))
old = json.load(open(os.path.join(HERE, "ka2_schemes.json")))
newp = os.path.join(HERE, "ka2_qr.json")
new = json.load(open(newp)) if os.path.exists(newp) else None


def panel_conv(ax, res, title):
    d = conv["res"][res]
    for step, col, lab in (("normal", "#D62728", "normal equations"),
                           ("qr", "#1F77B4", "QR (least squares)")):
        rows = d["step"][step]
        x = [r["cap"] for r in rows]
        y = [r["s"] for r in rows]
        ax.plot(x, y, "o-", color=col, ms=4, lw=1.4, label=lab)
    ax.axhline(d["s_true"], color="k", ls="--", lw=1.0)
    ax.text(2.1, d["s_true"], " truth %.3f" % d["s_true"], va="bottom", fontsize=9)
    ax.axvline(40, color="0.6", lw=0.8, ls=":")
    ax.text(40, ax.get_ylim()[0], " the T=200 run's cap", rotation=90, va="bottom",
            ha="right", fontsize=8, color="0.4")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("iteration cap of the solver", fontsize=10)
    ax.set_ylabel("fitted s (resolution scale)", fontsize=10)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)


def panel_widths(ax):
    labels, ov, nv = [], [], []
    for res in ("Z", "J"):
        for key, nm in (("pull_a_width", "a"), ("pull_s_width", "s")):
            labels.append("%s %s" % ("Z" if res == "Z" else "J/psi", nm))
            ov.append(old["cells"][res]["frozen"][key])
            nv.append(new["cells"][res]["frozen"][key] if new else np.nan)
    x = np.arange(len(labels))
    ax.axhspan(0.90, 1.10, color="0.85", zorder=0)
    ax.bar(x - 0.19, ov, 0.36, color="#D62728", alpha=0.55, label="normal equations (KA-L1)")
    ax.bar(x + 0.19, nv, 0.36, color="#1F77B4", alpha=0.85, label="QR (this run)")
    for i, v in enumerate(ov):
        ax.text(i - 0.19, v + 0.03, "%.2f" % v, ha="center", fontsize=7, color="#8B1A1A")
    for i, v in enumerate(nv):
        if np.isfinite(v):
            ax.text(i + 0.19, v + 0.03, "%.2f" % v, ha="center", fontsize=7, color="#123F6E")
    ax.axhline(1.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("pull width of the toys / quoted error", fontsize=10)
    ax.set_title("(c) T=200 toy pulls: the widths the iteration cap produced", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25, axis="y")


def panel_ratios(ax):
    labels, ov, nv = [], [], []
    for res in ("Z", "J"):
        for key, sig, nm in (("sd_a", "med_sig_a", "a"), ("sd_s", "med_sig_s", "s")):
            o = old["cells"][res]["frozen"]
            labels.append("%s %s" % ("Z" if res == "Z" else "J/psi", nm))
            ov.append(o[key] / o[sig])
            if new:
                n = new["cells"][res]["frozen"]
                nv.append(n[key] / n[sig])
            else:
                nv.append(np.nan)
    x = np.arange(len(labels))
    ax.axhspan(0.85, 1.15, color="0.85", zorder=0)
    ax.plot(x - 0.08, ov, "o", color="#D62728", ms=7, label="normal equations (KA-L1)")
    ax.plot(x + 0.08, nv, "s", color="#1F77B4", ms=7, label="QR (this run)")
    for i, v in enumerate(ov):
        ax.text(i - 0.08, v + 0.03, "%.3f" % v, ha="center", fontsize=7, color="#8B1A1A")
    for i, v in enumerate(nv):
        if np.isfinite(v):
            ax.text(i + 0.08, v + 0.03, "%.3f" % v, ha="center", fontsize=7, color="#123F6E")
    ax.axhline(1.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("scatter of the toys / median quoted error", fontsize=10)
    ax.set_title("(d) is the quoted error the scatter the toys show?", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25, axis="y")


def main():
    fig = plt.figure(figsize=(13.4, 9.0))
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.24)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])
    panel_conv(ax1, "Z", "(a) Z: the normal equations were still walking at 40 iterations")
    panel_conv(ax2, "J", "(b) J/psi: converged either way, but to a different minimum")
    panel_widths(ax3)
    panel_ratios(ax4)
    fig.suptitle("The fit's last structural defect was the solver: the normal equations had not converged", fontsize=13)
    out = os.path.join(FIG, "convergence.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("written", out)


main()
