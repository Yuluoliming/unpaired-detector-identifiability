"""
The pass/fail closure of the psi(2S) chain: read on the quantities the weight does not use.

Figure: figures/2026-11-29_psi2s_weight/closure.png
 (a) chi2 per bin for the seven closure variables, three weight sets: the full-data chain, the chain trained
     on half A checked on half A, and the same chain checked on half B; the black tick is the two halves of
     the data against each other (the noise floor), the dashed line is the Q1 line of 2.
 (b) ratio of the half-B chi2 to twice the halves' chi2.  The five variables the rake bins are the ratio 1
     by construction (the weights reproduce the training half exactly, so on the other half what is left is
     the statistics of the two halves); the two the weight does not use sit below 0.6.
usage: python -B plot_psi2s_closure.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "figures", "2026-11-29_psi2s_weight", "closure.png")
VAR = ("cos", "pbar", "pt", "mu_lo", "mu_hi", "dphi", "abs_eta_hi")
# constrained by the chain's own tables: mu_lo, mu_hi and dphi, abs_eta_hi are the rake's bins; pbar and pt are
# determined through the mu-pT bins and through the smooth spectrum.  cos is the only variable the weight never
# touches, and it is the only one whose closure is a test of the weight rather than of the data's statistics.
UNCONSTRAINED = {"cos"}


def main():
    d = json.load(open(os.path.join(HERE, "psi2s_weight.json")))
    ch = d["closure_halves"]
    a = [ch["weights_from_full_data"][k].get("chi2_per_bin") or 0.0 for k in VAR]
    b = [ch["weights_from_half_A_on_half_A"][k].get("chi2_per_bin") or 0.0 for k in VAR]
    c = [ch["weights_from_half_A_on_half_B"][k].get("chi2_per_bin") or 0.0 for k in VAR]
    h = [ch["data_half_A_against_half_B"][k].get("chi2_per_bin") or 0.0 for k in VAR]
    nb = [ch["weights_from_full_data"][k].get("bins") or 0 for k in VAR]
    x = np.arange(len(VAR))
    w = 0.26
    fig, ax = plt.subplots(2, 1, figsize=(11.0, 8.6), gridspec_kw={"height_ratios": [1.55, 1.0]})
    g = ax[0]
    g.bar(x - w, a, w, color="#3B82F6", label="full-data weights")
    g.bar(x, b, w, color="#8B5CF6", label="trained on half A, checked on A")
    g.bar(x + w, c, w, color="#10B981", label="trained on half A, checked on B")
    g.plot(x, h, "k_", markersize=18, mew=2.2, label="the two halves of the data")
    g.axhline(2.0, color="#EF4444", ls="--", lw=1.2, label="the line written before running (2 per bin)")
    g.axhline(1.0, color="#94A3B8", ls=":", lw=1.0)
    for i, cc in enumerate(c):
        if cc > 1.4:
            g.annotate("%.2f" % cc, (i + w, cc), textcoords="offset points", xytext=(0, 4), ha="center",
                       fontsize=8.5, color="#065F46")
    g.set_xticks(x)
    g.set_xticklabels(["%s" % k for k in VAR])
    g.set_ylabel("chi2 per bin")
    g.set_title("(a) closure on the fit's own variables (green bars above 1.4 annotated)", loc="left")
    g.legend(fontsize=8.5, loc="upper left", framealpha=0.95)
    g.set_ylim(0, max(3.8, max(c) * 1.16))

    g2 = ax[1]
    ratio = [c[i] / (2.0 * h[i]) if h[i] > 0 else 0.0 for i in range(len(VAR))]
    cols = ["#F59E0B" if VAR[i] in UNCONSTRAINED else "#10B981" for i in range(len(VAR))]
    g2.bar(x, ratio, 0.5, color=cols)
    g2.axhline(1.0, color="#EF4444", ls="--", lw=1.2)
    for i, r in enumerate(ratio):
        g2.annotate("%.2f" % r, (i, r), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=9)
    g2.set_xticks(x)
    g2.set_xticklabels(list(VAR))
    g2.set_ylabel("half-B chi2 / (2 x halves chi2)")
    g2.set_title("(b) the cross-half number is the halves' statistics for six of the seven", loc="left")
    g2.set_ylim(0, 1.62)
    g2.text(0.015, 0.97, "green: constrained by the chain's own tables (rake bins, smooth spectrum, or through\n"
                         "the mu-pT bins), so ratio 1 by construction;  orange: the decay angle, the only\n"
                         "variable the weight never touches",
            transform=g2.transAxes, fontsize=8.2, va="top",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=2.0))
    fig.suptitle("The psi(2S) chain closes on the decay angle and on pbar; the binned variables close by construction",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=150)
    print("wrote", OUT)
    print("full", ["%.2f" % v for v in a])
    print("A", ["%.2f" % v for v in b])
    print("B", ["%.2f" % v for v in c])
    print("halves", ["%.2f" % v for v in h])
    print("ratio", ["%.2f" % v for v in ratio])


if __name__ == "__main__":
    main()