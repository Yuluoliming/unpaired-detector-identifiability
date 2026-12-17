"""Paper figure: the per-slice closure laid out to make the EXTRAPOLATION visible.

The delivered simulator is trained on J/psi and Z anchors only; psi(2S) and
Upsilon(1S) never enter the loss or the truth mixture (enforced by
`enforce_hygiene`). This figure puts every slice of every region on one axis so
the reader can see that the two held-out bands land inside the same tolerance as
the trained one.

Run:  python src/dimuon_anchor/fig_extrapolation.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from dimuon_anchor.paths import (REPO_ROOT as ROOT, DATA as DATA_ROOT, OUT as OUT_ROOT, MODELS, PAPER_NUMBERS)

from dimuon_anchor.style import C, apply_style, savefig  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

HIST = OUT_ROOT / "ml" / "v26_meanlim" / "hist_validation.json"
UNC = OUT_ROOT / "ml" / "closure_uncertainties.json"
# corrected reconstruction (S6); the top-level hist_validation.json predates the fix


def main() -> int:
    apply_style()
    d = json.loads(HIST.read_text(encoding="utf-8"))
    u = json.loads(UNC.read_text(encoding="utf-8"))
    err = {(x["region"], x["ieta"], x["ipt"]): x["total"]
           for x in u["rows"]}
    tol = float(d["tolerance"])
    regions = [("jpsi", r"$J/\psi$  trained", C["model"]),
               ("psi2s", r"$\psi(2S)$  HELD OUT", C["model_alt"]),
               ("ups1s", r"$\Upsilon(1S)$  HELD OUT", C["third"])]

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.axhspan(1 - tol, 1 + tol, color=C["band"], alpha=0.35, zorder=0,
               label=f"$\\pm${int(tol*100)}% tolerance")
    ax.axhline(1.0, ls="--", lw=1.1, color=C["bg"], zorder=1)

    lo, hi = 1.0, 1.0
    for reg, _lab, _col in regions:
        rows = (d["regions"].get(reg) or {}).get("rows") or []
        for r in rows:
            e = err.get((reg, r["ieta"], r["ipt"]), 0.0)
            lo = min(lo, r["ratio"] - e)
            hi = max(hi, r["ratio"] + e)
    lo -= 0.04
    hi += 0.16          # room for the per-region label
    ax.set_ylim(lo, hi)

    x = 0.0
    ticks, labels = [], []
    for i, (reg, lab, col) in enumerate(regions):
        rows = (d["regions"].get(reg) or {}).get("rows") or []
        if not rows:
            continue
        ratios = np.array([r["ratio"] for r in rows])
        xs = x + np.arange(ratios.size)
        es = np.array([err.get((reg, r["ieta"], r["ipt"]), np.nan) for r in rows])
        ax.errorbar(xs, ratios, yerr=es, fmt="o", ms=6.0, color=col, zorder=3,
                    elinewidth=0.9, capsize=0, label=lab)
        med = float(np.median(ratios))
        npass = int(sum(1 for r in rows if r["dev"] <= tol))
        ax.hlines(med, xs.min() - 0.6, xs.max() + 0.6, color=col, lw=1.4,
                  ls=":", zorder=2)
        # clamp inside the axes: the Upsilon points reach 1.24 and would push the
        # label above ylim=1.30 where it is clipped
        ax.annotate(f"{npass}/{ratios.size}\nmedian {med:.3f}",
                    xy=(xs.min() - 0.3, hi - 0.02),
                    ha="left", va="top", fontsize=9.5, color=col, weight="bold")
        ticks.append(xs.mean())
        labels.append(lab.replace("  ", "\n"))
        x = xs.max() + 2.2
        if i < len(regions) - 1:
            ax.axvline(x - 1.1, color=C["bg"], lw=0.9, ls="-", alpha=0.6)

    ax.grid(False)   # reference style: no grid on comparison figures
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel(r"$\sigma_{\rm sim}/\sigma_{\rm data}$  per slice", fontsize=13)
    ax.legend(fontsize=8.0, loc="lower left", ncol=2, framealpha=0.95,
              borderpad=0.4, handletextpad=0.5, columnspacing=1.2)
    # put the method note OUTSIDE the axes so it cannot collide with the legend
    fig.subplots_adjust(bottom=0.26)
    fig.text(0.5, 0.035,
             "training set = $J/\\psi$ only (the $Z$ contributes no usable bin); "
             "held-out regions excluded from the loss and the truth mixture",
             ha="center", va="bottom", fontsize=8, style="italic", color=C["muted"])
    paths = savefig(fig, "extrapolation_closure", subdir="paper")
    for p in paths:
        print("wrote", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
