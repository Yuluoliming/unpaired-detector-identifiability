"""Figure for ktruth_z.py: the Z angular-coefficient truth group moves the twelve parameters by at most 0.012 sigma."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-11-29_fit_library", "truth_angular_z.png")
TITLE = "The Z angular coefficients are the smallest row in the table: at most 0.012 sigma"


def main():
    d = json.load(open(os.path.join(HERE, "ktruth_z.json"), encoding="utf-8"))
    names = d["names"]
    coefs = [c for c in d["row_quadrature_coefs"]]
    fig, ax = plt.subplots(1, 2, figsize=(15.0, 5.6))

    a = ax[0]
    vals = []
    for c in coefs:
        v = max(np.abs(np.array(p["shift_over_sigma"])).max() for p in d["points"] if "A%d" % p["coef"] == c)
        vals.append(float(v))
    xs = np.arange(len(coefs))
    a.bar(xs, vals, color="#3B82F6", width=0.66)
    for x, v in zip(xs, vals):
        a.text(x, v + 0.0006, "%.4f" % v, ha="center", fontsize=8)
    a.axhline(0.05, color="#EF4444", ls="--", lw=1.1)
    a.text(0.15, 0.0512, "prediction Z1: below 0.05", fontsize=8, color="#B91C1C")
    a.axhline(0.067, color="#6B7280", ls=":", lw=1.0)
    a.text(len(coefs) - 0.55, 0.0695, "the central-value row (A x T x U, 0.067)", ha="right", fontsize=8, color="#6B7280")
    a.set_xticks(xs)
    a.set_xticklabels(coefs, fontsize=9)
    a.set_ylabel("largest |shift| over the twelve parameters, in sigma")
    a.set_title("(a) one coefficient at a time, one sigma in every bin", fontsize=10)
    a.set_ylim(0, 0.08)
    a.grid(axis="y", alpha=0.3)

    b = ax[1]
    quad = np.array(d["row_quadrature"], float)
    xs = np.arange(12)
    b.bar(xs, quad, color="#10B981", width=0.68)
    for x, v in zip(xs, quad):
        b.text(x, v + 0.00025, "%.4f" % v, ha="center", fontsize=7.5, rotation=90)
    b.axhline(0.061, color="#F59E0B", ls="--", lw=1.1)
    b.text(0.2, 0.0625, "the J/psi spectrum group's largest row, 0.061", fontsize=8, color="#B45309")
    b.set_xticks(xs)
    b.set_xticklabels([n.replace("kappa", "k") for n in names], rotation=45, ha="right", fontsize=8)
    b.set_ylabel("combined one-sigma row, in sigma")
    b.set_title("(b) the five coefficients in quadrature: at most 0.012 sigma", fontsize=10)
    b.set_ylim(0, 0.072)
    b.grid(axis="y", alpha=0.3)

    fig.suptitle(TITLE, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=150)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
