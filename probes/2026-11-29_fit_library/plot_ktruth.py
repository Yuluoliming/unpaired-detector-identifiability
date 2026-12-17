"""Figure for ktruth.py: the spectrum-weight truth group moves nothing."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-11-29_fit_library", "truth_spectrum.png")

LAB = ("norm", "index", "curv")
TITLE = "The J/psi spectrum weight is the smallest systematic in the table, not the largest"


def main():
    d = json.load(open(os.path.join(HERE, "ktruth.json"), encoding="utf-8"))
    c = json.load(open(os.path.join(HERE, "ktruth_coherent.json"), encoding="utf-8"))
    names = d["names"]
    nodes = list(d["nodes_probed"])
    fig, ax = plt.subplots(1, 2, figsize=(15.0, 5.6))

    a = ax[0]
    xpos, val, col = [], [], []
    for i, lab in enumerate(LAB):
        for j, nd in enumerate(nodes):
            sel = [p for p in d["points"] if p["dir"] == lab and p["node"] == nd]
            v = max(np.abs(np.array(p["shift_over_sigma"])).max() for p in sel)
            xpos.append(i * 4 + j)
            val.append(float(v))
            col.append(["#3B82F6", "#8B5CF6", "#10B981"][i])
        v = float(np.abs(np.array(c["rows"][lab])).max())
        xpos.append(i * 4 + 3)
        val.append(v)
        col.append("#F59E0B")
    a.axhspan(0.3, 1.5, color="#F59E0B", alpha=0.10, lw=0)
    a.text(0.4, 1.36, "the draft predicted 0.3 to 1.5 sigma in this band", fontsize=8.5, color="#B45309")
    a.bar(xpos, val, color=col, width=0.72)
    for xx, vv in zip(xpos, val):
        a.text(xx, vv + 0.03, "%.3f" % vv, ha="center", fontsize=7.5, rotation=90)
    a.set_xticks(xpos)
    lab = []
    for nd in nodes:
        lab.append("n%d" % nd)
    lab.append("all")
    a.set_xticklabels(lab + lab + lab, fontsize=8)
    a.set_ylabel("largest |shift| over the twelve parameters, in sigma")
    a.set_title("(a) each one-sigma point of the spectrum: the largest parameter shift", fontsize=10)
    a.set_ylim(0, 1.62)
    a.grid(axis="y", alpha=0.3)
    a.text(0.02, 0.93, "blue: normalisation   purple: index   green: curvature   orange: all seven nodes",
           transform=a.transAxes, fontsize=8)

    b = ax[1]
    quad = np.zeros(12)
    dom = []
    for k in range(12):
        vals = [abs(np.array(d["rows"][lab])[k]) for lab in LAB]
        quad[k] = float(np.sqrt(sum(v * v for v in vals)))
        dom.append(LAB[int(np.argmax(vals))])
    xs = np.arange(12)
    ccol = ["#3B82F6" if s == "norm" else "#8B5CF6" if s == "index" else "#10B981" for s in dom]
    b.bar(xs, quad, color=ccol, width=0.7)
    for xx, vv in zip(xs, quad):
        if vv > 1e-4:
            b.text(xx, vv + 0.0018, "%.3f" % vv, ha="center", fontsize=7.5)
    b.axhline(0.316, color="#6B7280", ls=":", lw=1.0)
    b.text(11.4, 0.30, "the data-determined tier, 0.316", ha="right", fontsize=8, color="#6B7280")
    b.set_xticks(xs)
    b.set_xticklabels([n.replace("kappa", "k") for n in names], rotation=45, ha="right", fontsize=8)
    b.set_ylabel("combined one-sigma row, in sigma")
    b.set_title("(b) the three directions in quadrature: at most 0.045 sigma", fontsize=10)
    b.set_ylim(0, 0.36)
    b.grid(axis="y", alpha=0.3)

    fig.suptitle(TITLE, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=150)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
