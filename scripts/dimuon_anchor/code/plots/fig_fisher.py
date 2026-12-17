"""Fisher information spectrum of the response parameters.

Replaces the earlier identifiability figure, which illustrated a single-inclusive
width comparison. The measurable statement is the information spectrum: how
well each independent combination of the four response parameters is determined
by the 20 conditional mass spectra, and which combination is the weakest.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

import matplotlib.pyplot as plt  # noqa: E402
from plots.style import C, apply_style  # noqa: E402

D = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fisher_rank_verdict.json"
RAW = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fisher_rank.json"
NORM = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fisher_normalized.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "figures" / "paper"


def main() -> int:
    apply_style()
    d = json.loads(D.read_text(encoding="utf-8"))
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    norm = json.loads(NORM.read_text(encoding="utf-8"))
    # The published 96x was the eigen-ratio in MIXED parameter units and is not
    # invariant under rescaling b. Plot the unit-consistent spectrum instead.
    sig = np.array(norm["normalized_sigma_per_direction"])
    cond_norm = norm["jacobian_condition_number_normalized"]
    names = raw["parameters"]
    wdir = d["weakest_direction"]
    sdir = d["strongest_direction"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9),
                                   gridspec_kw={"width_ratios": [1.1, 1.0]})

    k = np.arange(len(sig))
    ax1.semilogy(k, sig, "o", color=C["model"], ms=8)
    for i, v in enumerate(sig):
        ax1.annotate(f"{v:.1e}", xy=(i, v), xytext=(0, 7),
                     textcoords="offset points", ha="center", fontsize=8)
    ax1.set_xlabel("rank of the Fisher eigen-direction")
    ax1.set_ylabel(r"$1/\sqrt{\lambda}$  (1$\sigma$ in units of $\theta_0$)")
    ax1.set_title(f"information spectrum, {raw['n_cells']} conditional cells", fontsize=10)
    ax1.set_xticks(k)
    note = (f"normalized Jacobian cond: {cond_norm:.0f}\n"
            f"no null direction: weakest / strongest = {sig[-1]/sig[0]:.0f}$\\times$")
    ax1.text(0.02, 0.97, note, transform=ax1.transAxes, va="top", fontsize=8,
             style="italic", color=C["muted"])

    y = np.arange(len(names))
    ax2.barh(y - 0.19, [sdir[n] for n in names], height=0.36,
             color=C["model"], label="best-constrained combination")
    ax2.barh(y + 0.19, [wdir[n] for n in names], height=0.36,
             color=C["model_alt"], label="weakest combination")
    ax2.set_yticks(y); ax2.set_yticklabels(names)
    ax2.axvline(0, color="k", lw=0.7)
    ax2.set_xlabel("eigenvector component")
    ax2.set_title("what the spectra constrain", fontsize=10)
    ax2.legend(fontsize=7.5, loc="lower right")
    ax2.grid(False)

    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fisher_information.{ext}", dpi=400, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / "fisher_information.png")
    print(f"  weakest direction: " + ", ".join(f"{n}={wdir[n]:+.3f}" for n in names))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
