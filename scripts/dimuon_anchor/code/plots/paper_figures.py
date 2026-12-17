"""Paper figures, all built on code/plots/style.py.

Produces the mass-independence figure in its CORRECTED form: the Z point is not
a usable resolution anchor (the Voigt variants span 828-2282 MeV depending on the
Lorentzian treatment), so the mass lever arm is 3.10-9.46 GeV, not 3.10-91.19.

Run:  python code/plots/paper_figures.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from plots.style import (C, FIGSIZE_SINGLE, FIGSIZE_WIDE, apply_style, note,  # noqa: E402
                         ratio_panels, savefig)

SUMMARY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json"
ZCORR = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "z_anchor_corrected.json"
PAPERPLOTS = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "paper_plots"
DEST = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "figures" / "paper"


def fig_mass_independence() -> dict:
    """Matched-cell comparison: the same (|eta|, pT) cell for all three resonances."""
    m = json.loads((ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/mass_independence_matched.json").read_text())
    cells = m["common_cells"]
    x = np.arange(len(cells))
    psi = np.array([c["psi2s_over_jpsi"] for c in cells])
    ups = np.array([c["ups1s_over_jpsi"] for c in cells])

    fig, ax = __import__("matplotlib.pyplot", fromlist=["plt"]).subplots(
        figsize=FIGSIZE_WIDE)
    ax.axhspan(0.95, 1.05, color=C["band"], alpha=0.55,
               label=r"$\pm5\%$")
    ax.axhline(1.0, color=C["ink"], lw=1.0)
    ax.plot(x, psi, "o", color=C["model"], label=r"$\psi(2S)/J/\psi$")
    ax.plot(x, ups, "s", color=C["model_alt"], label=r"$\Upsilon(1S)/J/\psi$")
    ax.set_ylim(0.82, 1.12)
    ax.set_xlabel(r"common $(|\eta|,p_T)$ cell")
    ax.set_ylabel(r"$(\sigma_m/\mu)$ relative to $J/\psi$")
    ax.legend(loc="lower left", fontsize=9, ncol=3)
    note(ax, "median 0.966 / 0.975; 9/10 and 5/10 within 5%", where="tr")
    paths = savefig(fig, "mass_independence_corrected", subdir="paper")
    return {"n_common_cells": len(cells),
            "median_psi2s_over_jpsi": float(np.median(psi)),
            "median_ups1s_over_jpsi": float(np.median(ups)),
            "frac_within_5pct_psi2s": float(np.mean(np.abs(psi - 1) <= 0.05)),
            "frac_within_5pct_ups1s": float(np.mean(np.abs(ups - 1) <= 0.05)),
            "figures": [str(p) for p in paths]}


def copy_paper_plots() -> list[str]:
    DEST.mkdir(parents=True, exist_ok=True)
    out = []
    for src in sorted(PAPERPLOTS.glob("*.png")):
        dst = DEST / src.name
        shutil.copy2(src, dst)
        out.append(str(dst))
    return out


def main() -> int:
    apply_style()
    res = fig_mass_independence()
    copied = copy_paper_plots()
    print(f"mass independence: {res['n_common_cells']} matched cells, "
          f"median psi2s/J/psi = {res['median_psi2s_over_jpsi']:.3f}, "
          f"median ups1s/J/psi = {res['median_ups1s_over_jpsi']:.3f}")
    for p in res["figures"]:
        print(f"  wrote {p}")
    print(f"copied {len(copied)} paper plots into {DEST}")
    (Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "figures" / "paper_figure_index.json").write_text(
        json.dumps({"mass_independence": res, "copied": copied}, indent=1),
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
